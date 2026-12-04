<?php
// Doc or Not? contact form (02/12/2026). The recipient address lives only in a settings file outside the web
// root (../../.doc-or-not/config.php), never in the page or in the repository.
// GET  -> {"t":..., "s":...}: a signed timestamp the page must send back with the message.
// POST -> name, email, message, topic, website (honeypot, must stay empty), t, s.
// Anti-spam: signed timestamp (a robot posting directly has none), at least 3 s and at most 2 h between loading
// the form and sending, a hidden field only robots fill in, 3 messages per hour per address and 20 per hour in all.
// Nothing is stored except one-hour counters keyed by a hash of the sender's IP address.
declare(strict_types=1);
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');

// 04/12: docornot.org serves from www/ (settings one level up), the old copy from www/doc-or-not/ (two levels up)
$base = is_dir(dirname(__DIR__) . '/.doc-or-not') ? dirname(__DIR__) . '/.doc-or-not' : dirname(__DIR__, 2) . '/.doc-or-not';
$cfg = @include $base . '/config.php';
if (!is_array($cfg) || empty($cfg['to']) || empty($cfg['secret'])) { http_response_code(500); echo '{"ok":false,"e":"config"}'; exit; }

function out(int $code, array $a): void { http_response_code($code); echo json_encode($a); exit; }
function sig(string $t, string $secret): string { return hash_hmac('sha256', 'doc-or-not|' . $t, $secret); }

if ($_SERVER['REQUEST_METHOD'] === 'GET') { $t = (string)time(); out(200, ['t' => $t, 's' => sig($t, $cfg['secret'])]); }
if ($_SERVER['REQUEST_METHOD'] !== 'POST') out(405, ['ok' => false, 'e' => 'method']);

$f = fn(string $k): string => trim((string)($_POST[$k] ?? ''));
$name = $f('name'); $email = $f('email'); $msg = $f('message'); $topic = $f('topic'); $hp = $f('website');
$t = $f('t'); $s = $f('s');

// Robots: pretend success so they learn nothing.
if ($hp !== '') out(200, ['ok' => true]);
if (!ctype_digit($t) || !hash_equals(sig($t, $cfg['secret']), $s)) out(400, ['ok' => false, 'e' => 'token']);
$age = time() - (int)$t;
if ($age < 3) out(200, ['ok' => true]);
if ($age > 7200) out(400, ['ok' => false, 'e' => 'expired']);

if (!filter_var($email, FILTER_VALIDATE_EMAIL) || strlen($email) > 200) out(400, ['ok' => false, 'e' => 'email']);
if (mb_strlen($name) > 100 || preg_match('/[\r\n]/', $name . $email)) out(400, ['ok' => false, 'e' => 'name']);
if (mb_strlen($msg) < 10 || mb_strlen($msg) > 5000) out(400, ['ok' => false, 'e' => 'message']);
$topics = ['model' => 'Suggest a model', 'bench' => 'Suggest a benchmark', 'support' => 'Support the project', 'other' => 'Other'];
$topicLabel = $topics[$topic] ?? 'Other';

// Rate limits: one-hour windows.
$rl = $base . '/rl'; if (!is_dir($rl)) @mkdir($rl, 0700, true);
$hour = intdiv(time(), 3600);
foreach (glob($rl . '/*') ?: [] as $old) if (strpos(basename($old), (string)$hour) === false) @unlink($old);
$ipKey = substr(hash('sha256', ($cfg['secret']) . ($_SERVER['REMOTE_ADDR'] ?? '')), 0, 24);
$bump = function (string $file, int $max): bool {
    $fp = fopen($file, 'c+'); if (!$fp) return true; flock($fp, LOCK_EX);
    $n = (int)stream_get_contents($fp); if ($n >= $max) { flock($fp, LOCK_UN); fclose($fp); return false; }
    ftruncate($fp, 0); rewind($fp); fwrite($fp, (string)($n + 1)); flock($fp, LOCK_UN); fclose($fp); return true;
};
if (!$bump("$rl/ip-$ipKey-$hour", 3) || !$bump("$rl/all-$hour", 20)) out(429, ['ok' => false, 'e' => 'rate']);

$subject = '=?UTF-8?B?' . base64_encode('[Doc or Not?] ' . $topicLabel . ($name !== '' ? ' — ' . $name : '')) . '?=';
$body = "Topic: $topicLabel\nFrom: " . ($name !== '' ? $name : '(no name)') . " <$email>\nSent: " . gmdate('Y-m-d H:i') . " UTC\n\n" . $msg . "\n";
$from = $cfg['from'] ?? 'noreply@prbibault.fr';
$headers = "From: Doc or Not? <$from>\r\nReply-To: $email\r\nMIME-Version: 1.0\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: 8bit";
$ok = mail($cfg['to'], $subject, $body, $headers, '-f' . $from);
out($ok ? 200 : 502, $ok ? ['ok' => true] : ['ok' => false, 'e' => 'send']);
