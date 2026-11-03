# Long-lived Windows speech worker used by VisionAssist (app/tts.py).
# One JSON request per line on stdin, one reply line on stdout:
#   {"cmd":"speak","text":"...","voice":"","out":"C:\\...\\x.wav"}  ->  OK | NOVOICE | ERR <message>
#   {"cmd":"voices"}                                                ->  VOICES ["Microsoft David Desktop", ...]
# Descriptions are always English, so only English (en-*) voices are used or offered, and the default
# voice is forced to an English one even if Windows' own default voice is another language.
$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $english = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en*' })
    $defaultVoice = $null
    if ($english.Count -gt 0) {
        $defaultVoice = $synth.Voice.Name
        if (-not ($english | Where-Object { $_.VoiceInfo.Name -eq $defaultVoice })) { $defaultVoice = $english[0].VoiceInfo.Name }
        $synth.SelectVoice($defaultVoice)
    }
    [Console]::Out.WriteLine('READY')
} catch {
    [Console]::Out.WriteLine('FATAL ' + ($_.Exception.Message -replace '[\r\n]+', ' '))
    exit 1
}
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ($line.Trim().Length -eq 0) { continue }
    try {
        $req = $line | ConvertFrom-Json
        if ($req.cmd -eq 'voices') {
            $names = @($english | ForEach-Object { $_.VoiceInfo.Name })
            [Console]::Out.WriteLine('VOICES ' + (ConvertTo-Json -Compress -InputObject $names))
            continue
        }
        if ($english.Count -eq 0) { [Console]::Out.WriteLine('NOVOICE'); continue }
        $want = $defaultVoice
        if ($req.voice -and ($english | Where-Object { $_.VoiceInfo.Name -eq [string]$req.voice })) { $want = [string]$req.voice }
        if ($synth.Voice.Name -ne $want) { $synth.SelectVoice($want) }
        $synth.Rate = 0; $synth.Volume = 100
        $synth.SetOutputToWaveFile([string]$req.out)
        try { $synth.Speak([string]$req.text) } finally { $synth.SetOutputToNull() }
        [Console]::Out.WriteLine('OK')
    } catch {
        [Console]::Out.WriteLine('ERR ' + ($_.Exception.Message -replace '[\r\n]+', ' '))
    }
}
