Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
"SAPI voices:"
$s.GetInstalledVoices() | ForEach-Object { "  " + $_.VoiceInfo.Name + " | " + $_.VoiceInfo.Culture + " | enabled=" + $_.Enabled }
"OneCore voices:"
Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens' -ErrorAction SilentlyContinue | ForEach-Object { "  " + $_.PSChildName }
"SAPI5 tokens:"
Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Speech\Voices\Tokens' -ErrorAction SilentlyContinue | ForEach-Object { "  " + $_.PSChildName }
"Audio devices:"
Get-CimInstance Win32_SoundDevice | ForEach-Object { "  " + $_.Name + " status=" + $_.Status }
"Default browser ProgId:"
(Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice' -ErrorAction SilentlyContinue).ProgId
"Audio services:"
Get-Service Audiosrv, AudioEndpointBuilder | ForEach-Object { "  " + $_.Name + " " + $_.Status }
"Python/pyttsx3:"
$py = "C:\Users\intel\VisionAssist\.venv\Scripts\python.exe"
if (Test-Path $py) { & $py -c "import importlib.util as u;print('pyttsx3',bool(u.find_spec('pyttsx3')))" } else { "venv python not at $py" }
Get-ChildItem C:\Users\intel\VisionAssist -Force | ForEach-Object { "  " + $_.Name }
