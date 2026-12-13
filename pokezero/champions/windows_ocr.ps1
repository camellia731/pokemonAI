$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$ocrType = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$resultType = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$languageType = [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]
$decoderType = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
$bitmapType = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Foundation, ContentType=WindowsRuntime]
$convert = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation?1'
} | Select-Object -First 1

function Wait-Operation($operation, [Type] $result) {
    $task = $convert.MakeGenericMethod($result).Invoke($null, @($operation))
    if (-not $task.Wait(1800)) { throw 'Windows OCR timed out' }
    return $task.Result
}

$japanese = $ocrType::TryCreateFromLanguage($languageType::new('ja'))
$english = $ocrType::TryCreateFromLanguage($languageType::new('en-US'))
while ($null -ne ($line = [Console]::ReadLine())) {
    $memory = $null
    $randomAccess = $null
    $bitmap = $null
    try {
        $request = ConvertFrom-Json -InputObject $line
        $engine = if ($request.numeric -and $null -ne $english) { $english } else { $japanese }
        if ($null -eq $engine) { throw 'Japanese Windows OCR is unavailable' }
        $png = [Convert]::FromBase64String($request.image)
        $memory = [System.IO.MemoryStream]::new($png, $false)
        $randomAccess = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($memory)
        $decoder = Wait-Operation ($decoderType::CreateAsync($randomAccess)) $decoderType
        $bitmap = Wait-Operation ($decoder.GetSoftwareBitmapAsync()) $bitmapType
        $result = Wait-Operation ($engine.RecognizeAsync($bitmap)) $resultType
        $text = ($result.Lines | ForEach-Object Text) -join ([Environment]::NewLine)
        [Console]::WriteLine((@{text = $text} | ConvertTo-Json -Compress))
    } catch {
        [Console]::WriteLine((@{error = $_.Exception.Message} | ConvertTo-Json -Compress))
    } finally {
        if ($null -ne $bitmap) { $bitmap.Dispose() }
        if ($null -ne $randomAccess) { $randomAccess.Dispose() }
        if ($null -ne $memory) { $memory.Dispose() }
    }
}
