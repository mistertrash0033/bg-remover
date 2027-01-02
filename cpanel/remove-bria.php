<?php
/*
 * BGPro BRIA RMBG-1.4 endpoint - fresh isolated test installation.
 * Directory layout beside this file:
 *   engine/bgpro-bria-centos7-x86_64
 *   engine/libonnxruntime.so.1
 *   engine/libonnxruntime.so.1.16.3
 *   engine/bria-rmbg-1.4-quantized.onnx
 *   output/ (writable)
 */
ini_set('display_errors', '0');
error_reporting(E_ALL);
@set_time_limit(180);
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store, no-cache, must-revalidate, max-age=0');

const BRIA_MODEL_SIZE = 44403226;
const BRIA_MODEL_SHA256 = 'a6648479275dfd0ede0f3a8abc20aa5c437b394681b05e5af6d268250aaf40f3';
const BRIA_MAX_UPLOAD = 10 * 1024 * 1024;
const BRIA_MAX_PIXELS = 12000000;

function bria_reply($success, $message, $extra = array(), $status = 200)
{
    http_response_code($status);
    echo json_encode(array_merge(array('success' => $success, 'message' => $message), $extra), JSON_UNESCAPED_SLASHES);
    exit;
}

function bria_disabled_functions()
{
    return array_filter(array_map('trim', explode(',', (string)ini_get('disable_functions'))));
}

function bria_alpha_stats($pngPath)
{
    if (!function_exists('imagecreatefrompng')) {
        return array('available' => false, 'reason' => 'PHP GD imagecreatefrompng is unavailable.');
    }
    $im = @imagecreatefrompng($pngPath);
    if (!$im) {
        return array('available' => false, 'reason' => 'Could not read the generated PNG with GD.');
    }
    if (!imageistruecolor($im)) {
        imagepalettetotruecolor($im);
    }
    $width = imagesx($im);
    $height = imagesy($im);
    $step = max(1, (int)floor(sqrt(max(1, ($width * $height) / 90000))));
    $samples = 0;
    $sum = 0;
    $min = 127;
    $max = 0;
    $transparent = 0;
    $solid = 0;
    for ($y = 0; $y < $height; $y += $step) {
        for ($x = 0; $x < $width; $x += $step) {
            $px = imagecolorat($im, $x, $y);
            // GD alpha 0 = opaque; 127 = transparent. Convert to opacity 0..127.
            $opacity = 127 - (($px >> 24) & 0x7F);
            $samples++;
            $sum += $opacity;
            $min = min($min, $opacity);
            $max = max($max, $opacity);
            if ($opacity <= 2) $transparent++;
            if ($opacity >= 120) $solid++;
        }
    }
    imagedestroy($im);
    return array(
        'available' => true,
        'width' => $width,
        'height' => $height,
        'samples' => $samples,
        'min_opacity_0_127' => $min,
        'max_opacity_0_127' => $max,
        'average_opacity_0_127' => $samples ? round($sum / $samples, 2) : 0,
        'transparent_samples_percent' => $samples ? round(100 * $transparent / $samples, 2) : 0,
        'solid_samples_percent' => $samples ? round(100 * $solid / $samples, 2) : 0
    );
}

function bria_health()
{
    $base = __DIR__;
    $engineDir = $base . '/engine';
    $binary = $engineDir . '/bgpro-bria-centos7-x86_64';
    $ortSoname = $engineDir . '/libonnxruntime.so.1';
    $ortVersioned = $engineDir . '/libonnxruntime.so.1.16.3';
    $model = $engineDir . '/bria-rmbg-1.4-quantized.onnx';
    $output = $base . '/output';

    $disabled = bria_disabled_functions();
    $execEnabled = function_exists('exec') && !in_array('exec', $disabled, true);
    $binaryExists = is_file($binary);
    $binaryReadable = $binaryExists && is_readable($binary);
    $binaryExecutableBit = $binaryExists && is_executable($binary);
    $binaryPermissions = $binaryExists ? substr(sprintf('%o', fileperms($binary)), -4) : null;
    $ortOk = is_file($ortSoname) && is_readable($ortSoname) && is_file($ortVersioned);
    $modelExists = is_file($model);
    $modelSize = $modelExists ? filesize($model) : null;
    $modelSizeOk = $modelExists && $modelSize === BRIA_MODEL_SIZE;
    $modelHash = $modelSizeOk ? hash_file('sha256', $model) : null;
    $modelHashOk = $modelHash !== null && hash_equals(BRIA_MODEL_SHA256, strtolower($modelHash));
    if (!is_dir($output)) {
        @mkdir($output, 0755, true);
    }
    $outputWritable = is_dir($output) && is_writable($output);

    $nativeLaunchOk = false;
    $nativeExitCode = null;
    $nativeExcerpt = null;
    $noSigmoidSupported = false;
    if ($execEnabled && $binaryExists && $ortOk) {
        $cmd = 'LD_LIBRARY_PATH=' . escapeshellarg($engineDir) . ' ' . escapeshellarg($binary) . ' --help 2>&1';
        $lines = array();
        $rc = 127;
        @exec($cmd, $lines, $rc);
        $nativeExitCode = $rc;
        $help = implode("\n", $lines);
        $nativeLaunchOk = ($rc === 0);
        $noSigmoidSupported = (strpos($help, '--no-sigmoid') !== false);
        $nativeExcerpt = trim(implode(' ', array_slice($lines, 0, 2)));
        if (strlen($nativeExcerpt) > 220) $nativeExcerpt = substr($nativeExcerpt, 0, 220);
    }

    $checks = array(
        'binary_exists' => $binaryExists,
        'binary_readable' => $binaryReadable,
        'binary_executable_bit' => $binaryExecutableBit,
        'binary_permissions_octal' => $binaryPermissions,
        'onnx_runtime_files_present' => $ortOk,
        'php_exec_enabled' => $execEnabled,
        'native_binary_launches' => $nativeLaunchOk,
        'native_exit_code' => $nativeExitCode,
        'native_supports_no_sigmoid' => $noSigmoidSupported,
        'model_exists' => $modelExists,
        'model_size_bytes' => $modelSize,
        'model_size_valid' => $modelSizeOk,
        'model_sha256_valid' => $modelHashOk,
        'gd_enabled' => extension_loaded('gd') && function_exists('imagecreatefrompng'),
        'output_folder_writable' => $outputWritable
    );
    $ready = $binaryExists && $binaryReadable && $ortOk && $execEnabled && $nativeLaunchOk && $noSigmoidSupported && $modelSizeOk && $modelHashOk && $checks['gd_enabled'] && $outputWritable;

    $reasons = array();
    if (!$binaryExists) $reasons[] = 'Native executable not found in engine/. Upload the GitHub Actions package with its folder structure intact.';
    elseif (!$binaryExecutableBit) $reasons[] = 'Executable permission bit is not set. Set engine/bgpro-bria-centos7-x86_64 to 755.';
    if (!$ortOk) $reasons[] = 'ONNX Runtime files missing. Keep both library files beside the executable in engine/.';
    if (!$execEnabled) $reasons[] = 'PHP exec() is disabled.';
    if ($execEnabled && $binaryExists && $ortOk && !$nativeLaunchOk) $reasons[] = 'Binary exists but Linux could not launch it. Check PHP error_log for missing shared libraries, permission denied, or host noexec restrictions.';
    if ($nativeLaunchOk && !$noSigmoidSupported) $reasons[] = 'The binary starts, but it is not the fresh BRIA build: --no-sigmoid was not found in --help.';
    if (!$modelExists) $reasons[] = 'BRIA model missing in engine/.';
    elseif (!$modelSizeOk) $reasons[] = 'BRIA model size is wrong; re-download the 44,403,226-byte official file.';
    elseif (!$modelHashOk) $reasons[] = 'BRIA model SHA-256 does not match the official pinned model; re-download it.';
    if (!$checks['gd_enabled']) $reasons[] = 'PHP GD extension is required.';
    if (!$outputWritable) $reasons[] = 'output/ folder is not writable.';

    return array(
        'ready' => $ready,
        'checks' => $checks,
        'native_output_excerpt' => $nativeExcerpt,
        'reasons' => $reasons,
        'model_expected_sha256' => BRIA_MODEL_SHA256,
        'model' => 'BRIA RMBG-1.4 Quantized ONNX'
    );
}

$health = bria_health();
if ($_SERVER['REQUEST_METHOD'] === 'GET') {
    bria_reply($health['ready'], $health['ready'] ? 'Fresh BRIA local engine is ready.' : 'BRIA setup is not ready. See individual checks and reasons.', $health, $health['ready'] ? 200 : 503);
}
if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    bria_reply(false, 'Use GET for health checks or POST an image for processing.', array(), 405);
}
if (!$health['ready']) {
    bria_reply(false, 'BRIA is not ready. Fix the health-check items before processing.', array('health' => $health), 503);
}
if (!isset($_FILES['image'])) {
    bria_reply(false, 'Select an image first.', array(), 400);
}
$upload = $_FILES['image'];
if (!isset($upload['error']) || is_array($upload['error'])) {
    bria_reply(false, 'Invalid upload request.', array(), 400);
}
if ($upload['error'] !== UPLOAD_ERR_OK) {
    $errors = array(
        UPLOAD_ERR_INI_SIZE => 'Image exceeds the PHP upload_max_filesize limit.',
        UPLOAD_ERR_FORM_SIZE => 'Image exceeds the form upload limit.',
        UPLOAD_ERR_PARTIAL => 'Image upload was incomplete.',
        UPLOAD_ERR_NO_FILE => 'No image was selected.',
        UPLOAD_ERR_NO_TMP_DIR => 'PHP temporary directory is unavailable.',
        UPLOAD_ERR_CANT_WRITE => 'Server could not save the uploaded image.',
        UPLOAD_ERR_EXTENSION => 'A PHP extension stopped the upload.'
    );
    bria_reply(false, isset($errors[$upload['error']]) ? $errors[$upload['error']] : 'Image upload failed.', array(), 400);
}
if ($upload['size'] <= 0 || $upload['size'] > BRIA_MAX_UPLOAD) {
    bria_reply(false, 'Image must be no larger than 10 MB.', array(), 400);
}
$imageInfo = @getimagesize($upload['tmp_name']);
if ($imageInfo === false || empty($imageInfo['mime'])) {
    bria_reply(false, 'Uploaded file is not a valid image.', array(), 400);
}
$mimeExt = array('image/jpeg' => 'jpg', 'image/png' => 'png', 'image/webp' => 'webp');
if (!isset($mimeExt[$imageInfo['mime']])) {
    bria_reply(false, 'Only JPG, PNG and WEBP images are supported.', array(), 400);
}
$width = (int)$imageInfo[0];
$height = (int)$imageInfo[1];
if ($width < 16 || $height < 16 || ($width * $height) > BRIA_MAX_PIXELS) {
    bria_reply(false, 'Image dimensions must be 16x16 or larger and no more than 12 megapixels.', array(), 400);
}

$engineDir = __DIR__ . '/engine';
$binary = $engineDir . '/bgpro-bria-centos7-x86_64';
$model = $engineDir . '/bria-rmbg-1.4-quantized.onnx';
$outputDir = __DIR__ . '/output';
$token = bin2hex(random_bytes(16));
$inputPath = $outputDir . '/bria-input-' . $token . '.' . $mimeExt[$imageInfo['mime']];
$outputName = 'bria-cutout-' . $token . '.png';
$outputPath = $outputDir . '/' . $outputName;
if (!move_uploaded_file($upload['tmp_name'], $inputPath)) {
    bria_reply(false, 'Could not move uploaded image into output/.', array(), 500);
}

// Exact BRIA reference normalization: RGB; pixel/255; mean=(.5,.5,.5); std=(1,1,1).
// BRIA's model graph already applies sigmoid. --no-sigmoid prevents applying it twice.
$cmd = 'LD_LIBRARY_PATH=' . escapeshellarg($engineDir)
    . ' ' . escapeshellarg($binary)
    . ' -i ' . escapeshellarg($inputPath)
    . ' -o ' . escapeshellarg($outputPath)
    . ' --model ' . escapeshellarg($model)
    . ' --mean ' . escapeshellarg('0.5,0.5,0.5')
    . ' --std ' . escapeshellarg('1,1,1')
    . ' --no-sigmoid -v 2>&1';
$nativeLines = array();
$nativeCode = 127;
@exec($cmd, $nativeLines, $nativeCode);
@unlink($inputPath);
if ($nativeCode !== 0 || !is_file($outputPath) || filesize($outputPath) <= 0) {
    @unlink($outputPath);
    error_log('BGPro BRIA inference failed. Exit=' . $nativeCode . '; ' . implode("\n", $nativeLines));
    bria_reply(false, 'Native BRIA inference failed. Check cPanel error_log for the native output.', array('native_exit_code' => $nativeCode, 'native_output' => array_slice($nativeLines, 0, 8)), 500);
}
$outputInfo = @getimagesize($outputPath);
if ($outputInfo === false || $outputInfo['mime'] !== 'image/png') {
    @unlink($outputPath);
    bria_reply(false, 'Native executable did not create a valid PNG.', array(), 500);
}
$stats = bria_alpha_stats($outputPath);
$scriptDir = rtrim(str_replace('\\', '/', dirname($_SERVER['SCRIPT_NAME'])), '/');
if ($scriptDir === '.' || $scriptDir === '/') $scriptDir = '';
$fileUrl = $scriptDir . '/output/' . rawurlencode($outputName);
bria_reply(true, 'BRIA RMBG-1.4 processing completed.', array(
    'file' => $fileUrl,
    'filename' => $outputName,
    'model' => 'BRIA RMBG-1.4 Quantized ONNX',
    'input_width' => $width,
    'input_height' => $height,
    'native_exit_code' => $nativeCode,
    'alpha_stats' => $stats
));
?>
