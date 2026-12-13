# Verify all original CSV fields and the added target logit with bounded memory.
# Run from repository root: pwsh -File analysis/activation_top/audit_large_csv.ps1
# Uses built-in .NET only. No inference, training, fitting or package installation.
param([switch]$FinalizeOnly)

# ---- Configuration ---------------------------------------------------------
$auditProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$auditModelsRoot = Join-Path $auditProjectRoot 'models'
$auditOutput = Join-Path $PSScriptRoot 'output/evaluation_audit_20261013/native'
$auditWorkers = 4
$auditPositionsPerEpoch = 106844
$auditEpochCount = 25
$auditVocabularySize = 4677
$auditRoundingTolerance = 0.00015
$auditDimensions = @(4, 8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 32, 64, 128, 256)
$auditSeeds = @(7, 42, 88, 123, 200, 314, 456, 555, 789, 999)
New-Item -ItemType Directory -Path $auditOutput -Force | Out-Null

# ---- Compiled streaming checks avoid repeated high-volume parsing ----------
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

public class CsvAuditRecord {
    public string file { get; set; }
    public int hidden_dim { get; set; }
    public int seed { get; set; }
    public long rows { get; set; }
    public long old_rows { get; set; }
    public string old_fingerprint { get; set; }
    public string new_projected_fingerprint { get; set; }
    public bool old_values_identical { get; set; }
    public bool epochs_complete { get; set; }
    public long invalid_target_rows { get; set; }
    public long rank1_rows { get; set; }
    public long rank2_rows { get; set; }
    public long rank3plus_rows { get; set; }
    public bool passed { get; set; }
    public string error { get; set; }
}

// Preserve ordered original field text, normalizing only line endings.
public class OrderedCsvHash : IDisposable {
    private IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private byte[] buffer = new byte[1024 * 1024];
    private int used = 0;
    public void Add(string line) {
        int required = Encoding.UTF8.GetMaxByteCount(line.Length) + 1;
        if (required > buffer.Length) throw new InvalidDataException("Unexpectedly long CSV line");
        if (used + required > buffer.Length) Flush();
        used += Encoding.UTF8.GetBytes(line.AsSpan(), buffer.AsSpan(used));
        buffer[used++] = 10;
    }
    private void Flush() {
        if (used > 0) hash.AppendData(buffer.AsSpan(0, used));
        used = 0;
    }
    public string Finish() { Flush(); return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(); }
    public void Dispose() { hash.Dispose(); }
}

public static class LargeCsvAudit {
    // Positions are reused, avoiding a string allocation for every numeric field.
    private static int Fields(string line, int[] starts, int[] lengths) {
        if (line.IndexOf('"') >= 0) throw new InvalidDataException("Quoted fields: use the CSV-aware Python audit");
        int start = 0, count = 0;
        while (true) {
            if (count >= starts.Length) throw new InvalidDataException("Unexpected CSV field count");
            int end = line.IndexOf(',', start);
            starts[count] = start;
            lengths[count] = (end < 0 ? line.Length : end) - start;
            count++;
            if (end < 0) return count;
            start = end + 1;
        }
    }
    private static double Number(string line, int index, int[] starts, int[] lengths) {
        return double.Parse(line.AsSpan(starts[index], lengths[index]), NumberStyles.Float, CultureInfo.InvariantCulture);
    }
    public static CsvAuditRecord One(string newPath, string oldPath, int positions, int epochs, int vocabulary, double tolerance) {
        var record = new CsvAuditRecord { file = Path.GetFileName(newPath) };
        var match = Regex.Match(record.file, @"hidden(\d+)_seed(\d+)\.csv$");
        record.hidden_dim = int.Parse(match.Groups[1].Value);
        record.seed = int.Parse(match.Groups[2].Value);
        try {
            using var oldStream = new StreamReader(oldPath, Encoding.UTF8, true);
            using var newStream = new StreamReader(newPath, Encoding.UTF8, true);
            string oldHeader = oldStream.ReadLine();
            string[] columns = newStream.ReadLine().Split(',');
            int targetIndex = Array.IndexOf(columns, "Target Logit");
            if (columns.Length != 16 || targetIndex < 0 || string.Join(",", columns.Where(x => x != "Target Logit")) != oldHeader)
                throw new InvalidDataException("Schema differs beyond Target Logit");
            int epochIndex = Array.IndexOf(columns, "Epoch");
            int rankIndex = Array.IndexOf(columns, "Target Rank");
            int firstIndex = Array.IndexOf(columns, "Top1 Logit");
            int secondIndex = Array.IndexOf(columns, "Top2 Logit");
            int[] starts = new int[16], lengths = new int[16];
            long[] epochRows = new long[epochs + 1];
            using var oldHash = new OrderedCsvHash();
            using var newHash = new OrderedCsvHash();
            string line;
            while ((line = oldStream.ReadLine()) != null) {
                if (line.IndexOf('"') >= 0) throw new InvalidDataException("Quoted original fields: use Python audit");
                oldHash.Add(line); record.old_rows++;
            }
            while ((line = newStream.ReadLine()) != null) {
                if (Fields(line, starts, lengths) != 16) throw new InvalidDataException("Invalid CSV row");
                int removeStart = starts[targetIndex];
                int removeLength = lengths[targetIndex] + 1;
                if (targetIndex == 15) removeStart--;
                newHash.Add(line.Remove(removeStart, removeLength));
                record.rows++;
                double epochValue = Number(line, epochIndex, starts, lengths);
                double rank = Number(line, rankIndex, starts, lengths);
                double target = Number(line, targetIndex, starts, lengths);
                double first = Number(line, firstIndex, starts, lengths);
                double second = Number(line, secondIndex, starts, lengths);
                bool epochValid = double.IsFinite(epochValue) && epochValue >= 1 && epochValue <= epochs && epochValue == Math.Truncate(epochValue);
                if (epochValid) epochRows[(int)epochValue]++;
                bool valid = epochValid && double.IsFinite(rank) && double.IsFinite(target) && double.IsFinite(first) && double.IsFinite(second)
                    && rank >= 1 && rank <= vocabulary && rank == Math.Truncate(rank) && first >= second && target <= first + tolerance;
                if (rank == 1) { record.rank1_rows++; valid &= target == first; }
                else if (rank == 2) { record.rank2_rows++; valid &= target == second; }
                else { record.rank3plus_rows++; valid &= target <= second + tolerance; }
                if (!valid) record.invalid_target_rows++;
            }
            record.old_fingerprint = oldHash.Finish();
            record.new_projected_fingerprint = newHash.Finish();
            record.old_values_identical = record.rows == record.old_rows && record.old_fingerprint == record.new_projected_fingerprint;
            record.epochs_complete = epochRows.Skip(1).All(n => n == positions) && record.rows == (long)positions * epochs;
            record.passed = record.old_values_identical && record.epochs_complete && record.invalid_target_rows == 0;
        } catch (Exception error) { record.error = error.Message; record.passed = false; }
        return record;
    }
    public static void All(string modelsRoot, string output, int workers, int positions, int epochs, int vocabulary, double tolerance) {
        string newDirectory = Path.Combine(modelsRoot, "twolayers_10-random-seeds", "checkpoint");
        string[] files = Directory.GetFiles(newDirectory, "evaluation_CLD_twolayers_*.csv");
        int completed = 0;
        Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = workers }, file => {
            int seed = int.Parse(Regex.Match(file, @"_seed(\d+)\.csv$").Groups[1].Value);
            string oldGroup = seed == 42 || seed == 123 || seed == 456 ? "twolayers_3-random-seeds" : "twolayers_7-random-seeds";
            string oldPath = Path.Combine(modelsRoot, oldGroup, "checkpoint", Path.GetFileName(file));
            var result = One(file, oldPath, positions, epochs, vocabulary, tolerance);
            File.WriteAllText(Path.Combine(output, result.file + ".json"), JsonSerializer.Serialize(result));
            int current = Interlocked.Increment(ref completed);
            Console.WriteLine(current + "/" + files.Length + " " + result.file + ": passed=" + result.passed);
        });
    }
}
'@

# ---- Run full-grid checks; original input files are read-only ----------------
if (-not $FinalizeOnly) {
    [LargeCsvAudit]::All($auditModelsRoot, $auditOutput, $auditWorkers, $auditPositionsPerEpoch,
        $auditEpochCount, $auditVocabularySize, $auditRoundingTolerance)
}

# ---- Verify the completed grid and write shared audit evidence --------------
$auditRecords = @()
foreach ($auditDimension in $auditDimensions) {
    foreach ($auditSeed in $auditSeeds) {
        $auditName = "evaluation_CLD_twolayers_hidden${auditDimension}_seed${auditSeed}.csv"
        $auditRecordPath = Join-Path $auditOutput ($auditName + '.json')
        if (-not (Test-Path -LiteralPath $auditRecordPath)) { throw "Incomplete audit: $auditName" }
        $auditNewPath = Join-Path $auditModelsRoot "twolayers_10-random-seeds/checkpoint/$auditName"
        $auditOldGroup = if ($auditSeed -in @(42, 123, 456)) { 'twolayers_3-random-seeds' } else { 'twolayers_7-random-seeds' }
        $auditOldPath = Join-Path $auditModelsRoot "$auditOldGroup/checkpoint/$auditName"
        $auditRecordTime = (Get-Item -LiteralPath $auditRecordPath).LastWriteTimeUtc
        if ((Get-Item -LiteralPath $auditNewPath).LastWriteTimeUtc -gt $auditRecordTime -or
            (Get-Item -LiteralPath $auditOldPath).LastWriteTimeUtc -gt $auditRecordTime) {
            throw "Inputs changed since audit: $auditName"
        }
        $auditRecords += Get-Content -LiteralPath $auditRecordPath -Raw | ConvertFrom-Json
    }
}
$auditParent = Split-Path $auditOutput -Parent
$auditRecords | Export-Csv -LiteralPath (Join-Path $auditParent 'per_file_audit.csv') -NoTypeInformation -Encoding utf8
$auditRecords | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $auditParent 'per_file_details.json') -Encoding utf8

# Co-located ablation files are unchanged copies, not updated full-model outputs.
$auditAblation = @()
foreach ($auditExtra in Get-ChildItem -LiteralPath (Join-Path $auditModelsRoot 'twolayers_10-random-seeds/checkpoint') -Filter '*.csv' -File) {
    if ($auditExtra.Name -like 'evaluation_CLD_twolayers_*') { continue }
    $auditReference = Join-Path $auditModelsRoot ('ablation_10-random-seeds/checkpoint/' + $auditExtra.Name)
    $auditAblation += [pscustomobject]@{
        file = $auditExtra.Name
        byte_identical = (Get-FileHash -LiteralPath $auditExtra.FullName -Algorithm SHA256).Hash -eq
                        (Get-FileHash -LiteralPath $auditReference -Algorithm SHA256).Hash
    }
}
$auditAblation | Export-Csv -LiteralPath (Join-Path $auditParent 'co_located_ablation_audit.csv') -NoTypeInformation -Encoding utf8
$auditPassed = @($auditRecords | Where-Object passed).Count
$auditSummary = [ordered]@{
    date = '2026-10-13'
    files = $auditRecords.Count
    passed_files = $auditPassed
    rows = ($auditRecords | Measure-Object rows -Sum).Sum
    changed_old_rows = if (@($auditRecords | Where-Object { -not $_.old_values_identical }).Count -eq 0) { 0 } else { $null }
    all_passed = $auditPassed -eq ($auditDimensions.Count * $auditSeeds.Count)
    scope = 'Complete 150-file two-hidden-layer grid; co-located ablation copies checked separately.'
    comparison = 'Ordered SHA256 of all original CSV field text, removing Target Logit and normalizing line endings; every row included.'
    target_validation = 'All rows finite/rank-order checked; rank1 and rank2 target logits equal the corresponding stored leading logits.'
    limits = 'Rank>=3 targets are consistency-checked, not independently recomputed from .pth.'
    ablation_files = $auditAblation.Count
    ablation_byte_identical = @($auditAblation | Where-Object byte_identical).Count
}
$auditSummary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $auditParent 'summary.json') -Encoding utf8
$auditSummary | ConvertTo-Json -Depth 8
if (-not $auditSummary.all_passed) { throw 'Evaluation audit did not pass completely.' }
