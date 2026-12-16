// RGB Fusion offline ZIP downloader. Build with the .NET Framework 4.8 compiler:
// csc /target:winexe /platform:x64 /optimize+ /codepage:65001 /win32icon:assets\rgbmocap.ico /out:RGB.Fusion.Download.exe /r:System.Windows.Forms.dll /r:System.Drawing.dll installer\FusionDownload.cs
// Optional /resource:parts.sha256,parts.sha256 embeds one SHA256SUMS line per part for automatic repair.
// No runtime options, installer or external configuration files are required.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Cache;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("RGB Fusion Download")]
[assembly: AssemblyProduct("RGB Fusion")]
[assembly: AssemblyVersion("5.0.0.0")]

namespace RGBFusion {
    internal static class Release {
        internal const string Root = "https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/";
        internal const long Total = 68362342373L, Chunk = 2000000000L;
        internal const string SHA256 = "1f66acc61adbfaadaf950f4d633bf392be081a0e15b68dd162e0264888846b0b";
        internal const string Name = "RGB Fusion.zip";
        internal static string Asset(int index) {
            return "RGB.Fusion.zip." + (index + 1).ToString("D3", CultureInfo.InvariantCulture);
        }

        // If present, pins are embedded at compile time. The complete ZIP pin is always mandatory.
        internal static string[] LoadPins(Stream source, int count) {
            if (source == null) return null;
            var pins = new string[count];
            using (var reader = new StreamReader(source)) {
                for (int i = 0; i < count; ++i) {
                    var line = reader.ReadLine();
                    if (line == null || line.Length < 66 || line.Substring(64).Trim() != Asset(i) ||
                        !System.Text.RegularExpressions.Regex.IsMatch(line, "^[a-fA-F0-9]{64} "))
                        throw new InvalidDataException("Invalid embedded part checksums.");
                    pins[i] = line.Substring(0, 64).ToLowerInvariant();
                }
                if (!reader.EndOfStream) throw new InvalidDataException("Unexpected extra part checksums.");
            }
            return pins;
        }

        internal static Uri Redirect(Uri from, string location) {
            Uri next;
            if (String.IsNullOrEmpty(location) || !Uri.TryCreate(from, location, out next) ||
                next.Scheme != Uri.UriSchemeHttps || !next.IsDefaultPort || next.UserInfo.Length != 0 ||
                (next.Host != "github.com" && next.Host != "release-assets.githubusercontent.com" &&
                 next.Host != "objects.githubusercontent.com" && next.Host != "github-releases.githubusercontent.com" &&
                 next.Host != "github-production-release-asset-2e65be.s3.amazonaws.com"))
                throw new InvalidDataException("Unexpected redirect from GitHub.");
            return next;
        }

        // Some networks ignore Range. In that case the caller discards the duplicate prefix.
        internal static long Validate(int code, long length, string range, long offset, long size) {
            if (offset >= 0 && offset < size) {
                if (code == 200 && length == size && String.IsNullOrEmpty(range)) return offset;
                string expected = String.Format(CultureInfo.InvariantCulture, "bytes {0}-{1}/{2}", offset, size - 1, size);
                if (code == 206 && length == size - offset && range == expected) return 0;
            }
            throw new InvalidDataException("GitHub sent an unexpected file size or byte range.");
        }

        internal static void Read(int part, long offset, long size, CancellationToken stop, Action<Stream,long> receive) {
            Uri uri = new Uri(Root + Asset(part));
            for (int hop = 0; hop < 6; ++hop) {
                stop.ThrowIfCancellationRequested();
                var request = (HttpWebRequest)WebRequest.Create(uri);
                request.UserAgent = "RGB-Fusion-Download/5.0";
                request.AllowAutoRedirect = false;
                request.CachePolicy = new RequestCachePolicy(RequestCacheLevel.NoCacheNoStore);
                request.Timeout = 30000;
                request.ReadWriteTimeout = 60000;
                if (offset > 0) request.AddRange(offset);
                using (stop.Register(request.Abort))
                using (var response = (HttpWebResponse)request.GetResponse()) {
                    int status = (int)response.StatusCode;
                    if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
                        uri = Redirect(uri, response.Headers[HttpResponseHeader.Location]);
                        continue;
                    }
                    long skip = Validate(status, response.ContentLength, response.Headers[HttpResponseHeader.ContentRange], offset, size);
                    using (var body = response.GetResponseStream()) receive(body, skip);
                    return;
                }
            }
            throw new InvalidDataException("Too many redirects from GitHub.");
        }
    }

    internal sealed class Transfer {
        internal delegate void Reader(int part, long offset, long size, CancellationToken stop, Action<Stream,long> receive);
        readonly long total, chunk;
        readonly string expected;
        readonly string[] pins;
        readonly Reader read;
        readonly CancellationToken stop;
        readonly Action<string,long> progress;
        readonly byte[] buffer = new byte[1024 * 1024];
        readonly int wait;
        internal Transfer(long total, long chunk, string expected, string[] pins, Reader read,
            CancellationToken stop, Action<string,long> progress, int wait = 1000) {
            this.total = total;
            this.chunk = chunk;
            this.expected = expected;
            this.pins = pins;
            this.read = read;
            this.stop = stop;
            this.progress = progress;
            this.wait = wait;
        }

        internal string Partial(string file) { return file + ".rgbfusion-" + expected.Substring(0, 12) + ".partial"; }

        static int Next(Stream source, byte[] block, long remaining) {
            int n = source.Read(block, 0, (int)Math.Min(remaining, block.Length));
            if (n == 0) throw new EndOfStreamException("GitHub closed the connection early.");
            return n;
        }

        void Fetch(FileStream output, int part, bool repair) {
            long start = part * chunk, end = Math.Min(total, start + chunk);
            string title = repair ? "Repairing download" : "Downloading RGB Fusion";
            for (int attempt = 0; ; ++attempt) {
                stop.ThrowIfCancellationRequested();
                progress(title, output.Position);
                try {
                    read(part, output.Position - start, end - start, stop, delegate(Stream source, long skip) {
                        while (skip > 0) {
                            stop.ThrowIfCancellationRequested();
                            progress("Resuming download", output.Position);
                            skip -= Next(source, buffer, skip);
                        }
                        while (output.Position < end) {
                            stop.ThrowIfCancellationRequested();
                            int n = Next(source, buffer, end - output.Position);
                            stop.ThrowIfCancellationRequested();
                            output.Write(buffer, 0, n);
                            progress(title, output.Position);
                        }
                    });
                    if (output.Position != end) throw new EndOfStreamException();
                    return;
                } catch (Exception ex) {
                    stop.ThrowIfCancellationRequested();
                    var web = ex as WebException;
                    if (web != null && web.Response != null) web.Response.Close();
                    if ((web == null && !(ex is IOException)) || attempt >= 5 || output.Position >= end) throw;
                    progress("Connection interrupted. Retrying…", output.Position);
                    if (stop.WaitHandle.WaitOne(wait << attempt)) stop.ThrowIfCancellationRequested();
                }
            }
        }

        string Hash(FileStream input, long size, string title) {
            using (var hash = System.Security.Cryptography.SHA256.Create()) {
                while (size > 0) {
                    stop.ThrowIfCancellationRequested();
                    int n = input.Read(buffer, 0, (int)Math.Min(size, buffer.Length));
                    if (n == 0) throw new EndOfStreamException("The saved file is incomplete.");
                    hash.TransformBlock(buffer, 0, n, null, 0);
                    size -= n;
                    progress(title, input.Position);
                }
                hash.TransformFinalBlock(buffer, 0, 0);
                return BitConverter.ToString(hash.Hash).Replace("-", "").ToLowerInvariant();
            }
        }

        bool Verify(FileStream file) {
            file.Flush(true);
            file.Position = 0;
            return file.Length == total && Hash(file, total, "Checking SHA-256") == expected;
        }

        bool Repair(FileStream file) {
            if (pins == null) return false;
            for (int i = 0; i < pins.Length; ++i) {
                long start = i * chunk;
                file.Position = start;
                if (Hash(file, Math.Min(chunk, total - start), "Checking individual parts") == pins[i]) continue;
                file.Position = start;
                Fetch(file, i, true);
            }
            return Verify(file);
        }

        [StructLayout(LayoutKind.Sequential)]
        struct ByHandleFileInformation {
            public uint FileAttributes;
            public System.Runtime.InteropServices.ComTypes.FILETIME CreationTime, LastAccessTime, LastWriteTime;
            public uint VolumeSerialNumber, FileSizeHigh, FileSizeLow, NumberOfLinks, FileIndexHigh, FileIndexLow;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool GetFileInformationByHandle(Microsoft.Win32.SafeHandles.SafeFileHandle handle,
                                                      out ByHandleFileInformation info);

        static void CheckPartial(FileStream output) {
            // Check the exclusive write handle itself before appending or repairing any bytes.
            ByHandleFileInformation info;
            if (!GetFileInformationByHandle(output.SafeFileHandle, out info))
                throw new IOException("Cannot check the partial file. Choose a local NTFS drive.",
                    new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error()));
            if (info.NumberOfLinks != 1)
                throw new IOException("The partial file must have exactly one hard link. Choose a different name.");
        }

        internal void Save(string file) {
            stop.ThrowIfCancellationRequested();
            file = Path.GetFullPath(file);
            if (!String.Equals(Path.GetExtension(file), ".zip", StringComparison.OrdinalIgnoreCase) ||
                file.StartsWith(@"\\") || file.IndexOf(':', 2) != -1)
                throw new IOException("Choose a local folder and a file name ending in .zip.");
            if (File.Exists(file) || Directory.Exists(file))
                throw new IOException("That file already exists. Choose a different name.");
            string temp = Partial(file);
            if (File.Exists(temp) && (File.GetAttributes(temp) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("Choose a different name. The partial file cannot be a shortcut.");
            var drive = new DriveInfo(Path.GetPathRoot(file));
            if (drive.DriveType == DriveType.Network || drive.DriveFormat == "FAT32")
                throw new IOException("Choose a local drive that supports large files, such as NTFS.");
            using (var output = new FileStream(temp, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None,
                                               1024 * 1024, FileOptions.SequentialScan)) {
                CheckPartial(output);
                if (output.Length > total) throw new IOException("The partial file is too large. Choose a different name.");
                if (drive.AvailableFreeSpace < total - output.Length)
                    throw new IOException("This drive needs more free space to finish the ZIP.");
                output.Position = output.Length;
                while (output.Position < total) Fetch(output, (int)(output.Position / chunk), false);
                if (!Verify(output) && !Repair(output))
                    throw new InvalidDataException("SHA-256 mismatch. The partial file was kept. Use a new name to download a fresh copy.");
            }
            stop.ThrowIfCancellationRequested();
            File.Move(temp, file); // Never replace an existing ZIP, even if created during verification.
        }
    }

    internal sealed class DownloadWindow : Form {
        static readonly Color Ink = Color.FromArgb(13, 21, 36);
        static readonly Color Mint = Color.FromArgb(90, 227, 210);
        static readonly Color Muted = Color.FromArgb(184, 200, 220);
        readonly Label heading, percent, details, hint;
        readonly Panel fill;
        readonly Button action, browse;
        readonly System.Windows.Forms.Timer clock = new System.Windows.Forms.Timer();
        CancellationTokenSource stop;
        readonly object sync = new object();
        string path, phase;
        long bytes;
        bool closing, complete;

        Label Caption(int x, int y, int width, int height, string text, Color color, int size, bool bold) {
            var label = new Label { Location = new Point(x, y), Size = new Size(width, height), Text = text,
                ForeColor = color, TextAlign = ContentAlignment.MiddleLeft, UseMnemonic = false, AutoEllipsis = true,
                Font = new Font("Segoe UI", size, bold ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Pixel) };
            Controls.Add(label);
            return label;
        }
        Button Command(string text, int x, int width, bool primary) {
            var button = new Button { Location = new Point(x, 289), Size = new Size(width, 42),
                ForeColor = primary ? Ink : Muted, BackColor = primary ? Mint : Color.FromArgb(29, 42, 63),
                FlatStyle = FlatStyle.Flat, Text = text, Cursor = Cursors.Hand,
                Font = new Font("Segoe UI", 15, FontStyle.Bold, GraphicsUnit.Pixel) };
            button.FlatAppearance.BorderSize = 0;
            Controls.Add(button);
            return button;
        }

        internal DownloadWindow() {
            Text = "Download RGB Fusion";
            BackColor = Ink;
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(664, 362);
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            Controls.Add(new PictureBox { Location = new Point(32, 27), Size = new Size(46, 46),
                Image = Icon.ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom });
            Caption(91, 26, 227, 46, "RGB Fusion", Color.White, 23, true);
            Caption(338, 26, 294, 46, "Windows x64    /    NVIDIA    /    68.36 GB", Muted, 14, false).TextAlign = ContentAlignment.MiddleRight;
            heading = Caption(32, 94, 524, 38, "Save the offline ZIP", Color.White, 22, true);
            percent = Caption(547, 94, 85, 38, "", Mint, 19, true);
            percent.TextAlign = ContentAlignment.MiddleRight;
            var rail = new Panel { Location = new Point(32, 150), Size = new Size(600, 6), BackColor = Color.FromArgb(41,58,81) };
            fill = new Panel { Size = new Size(0, 6), BackColor = Mint };
            rail.Controls.Add(fill);
            Controls.Add(rail);
            details = Caption(32, 170, 600, 34, "Source    github.com/padavanr/RGB-Fusion   ·   v5.0.0", Muted, 16, false);
            hint = Caption(32, 206, 600, 61, "Save the ZIP on a local drive. Allow another 80 GB for extraction.\r\nTo resume later, select the same folder and file name.", Muted, 16, false);
            action = Command("Save ZIP…", 476, 156, true);
            browse = Command("Save as…", 341, 124, false);
            browse.Visible = false;
            AcceptButton = action;
            action.Click += delegate {
                if (complete) { Close(); return; }
                if (stop != null) { Pause(); return; }
                if (path == null) Pick(); else StartTransfer();
            };
            browse.Click += delegate { Pick(); };
            clock.Interval = 200;
            clock.Tick += delegate { RenderProgress(); };
            FormClosing += delegate(object sender, FormClosingEventArgs args) {
                if (stop != null) {
                    closing = true;
                    args.Cancel = true;
                    Pause();
                }
            };
        }
        void Pick() {
            using (var dialog = new SaveFileDialog { FileName = Release.Name, DefaultExt = "zip",
                Filter = "ZIP archive (*.zip)|*.zip", Title = "Save RGB Fusion or resume a partial download",
                CheckPathExists = true, OverwritePrompt = false, RestoreDirectory = true }) {
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                path = dialog.FileName;
            }
            StartTransfer();
        }

        void Pause() {
            action.Enabled = false;
            action.Text = "Pausing…";
            stop.Cancel();
        }

        void UpdateProgress(string title, long count) {
            lock (sync) { phase = title; bytes = count; }
        }

        void RenderProgress() {
            string status;
            long value;
            lock (sync) { status = phase; value = bytes; }
            heading.Text = status;
            fill.Width = (int)(600 * value / Release.Total);
            percent.Text = (100 * value / Release.Total).ToString(CultureInfo.InvariantCulture) + "%";
            details.Text = String.Format(CultureInfo.InvariantCulture, "{0:F2} GB of {1:F2} GB", value / 1e9, Release.Total / 1e9);
        }

        async void StartTransfer() {
            stop = new CancellationTokenSource();
            var token = stop.Token;
            action.Text = "Pause";
            browse.Visible = false;
            hint.Text = path;
            UpdateProgress("Preparing download", 0);
            RenderProgress();
            clock.Start();
            try {
                await Task.Run(delegate {
                    var pins = Release.LoadPins(Assembly.GetExecutingAssembly().GetManifestResourceStream("parts.sha256"),
                        (int)((Release.Total + Release.Chunk - 1) / Release.Chunk));
                    var transfer = new Transfer(Release.Total, Release.Chunk, Release.SHA256, pins, Release.Read, token, UpdateProgress);
                    transfer.Save(path);
                });
                complete = true;
            } catch (Exception ex) {
                clock.Stop();
                RenderProgress();
                if (token.IsCancellationRequested) {
                    heading.Text = "Download paused";
                    hint.Text = path;
                    action.Text = "Resume";
                } else {
                    heading.Text = "Download stopped";
                    hint.Text = ex.Message;
                    action.Text = "Retry";
                }
                browse.Visible = true;
            } finally {
                clock.Stop();
                stop.Dispose();
                stop = null;
                action.Enabled = true;
            }
            if (complete) {
                fill.Width = 600;
                percent.Text = "100%";
                heading.Text = "ZIP saved and verified";
                details.Text = "Extract the full ZIP, then open RGB Fusion.exe.";
                hint.Text = path;
                action.Text = "Close";
            }
            if (closing) Close();
        }

        protected override void Dispose(bool disposing) {
            if (disposing) clock.Dispose();
            base.Dispose(disposing);
        }

        [STAThread]
        static void Main() {
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new DownloadWindow());
        }
    }
}
