# Long-lived Windows speech worker used by VisionAssist (app/tts.py).
# One JSON request per line on stdin, one reply line on stdout:
#   {"cmd":"speak","text":"...","voice":"","lang":"en","rate":0,"out":"C:\\...\\x.wav"}  ->  OK | NOVOICE | ERR <message>
#   {"cmd":"voices","lang":"en"}                                                     ->  VOICES ["Microsoft David Desktop", ...]
# Voices are filtered by culture prefix (en-*, hi-*). Hindi needs a Windows Hindi voice (e.g. Microsoft Kalpana /
# Hemant from the Hindi language pack); without one the reply is NOVOICE and the app falls back to Piper / the browser.
$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $all = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled })
    [Console]::Out.WriteLine('READY')
} catch {
    [Console]::Out.WriteLine('FATAL ' + ($_.Exception.Message -replace '[\r\n]+', ' '))
    exit 1
}
function VoicesFor([string]$lang) {
    if (-not $lang) { $lang = 'en' }
    return @($all | Where-Object { $_.VoiceInfo.Culture.Name -like ($lang + '*') })
}
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ($line.Trim().Length -eq 0) { continue }
    try {
        $req = $line | ConvertFrom-Json
        $voices = VoicesFor ([string]$req.lang)
        if ($req.cmd -eq 'voices') {
            $names = @($voices | ForEach-Object { $_.VoiceInfo.Name })
            [Console]::Out.WriteLine('VOICES ' + (ConvertTo-Json -Compress -InputObject $names))
            continue
        }
        if ($voices.Count -eq 0) { [Console]::Out.WriteLine('NOVOICE'); continue }
        $want = $voices[0].VoiceInfo.Name
        if ($req.voice -and ($voices | Where-Object { $_.VoiceInfo.Name -eq [string]$req.voice })) { $want = [string]$req.voice }
        if ($synth.Voice.Name -ne $want) { $synth.SelectVoice($want) }
        $rate = 0
        if ($null -ne $req.rate) { $rate = [int]$req.rate }
        $synth.Rate = [Math]::Max(-10, [Math]::Min(10, $rate)); $synth.Volume = 100
        $synth.SetOutputToWaveFile([string]$req.out)
        try { $synth.Speak([string]$req.text) } finally { $synth.SetOutputToNull() }
        [Console]::Out.WriteLine('OK')
    } catch {
        [Console]::Out.WriteLine('ERR ' + ($_.Exception.Message -replace '[\r\n]+', ' '))
    }
}
