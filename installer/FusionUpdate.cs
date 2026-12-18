// Built by tools/package_fusion_update.py. Double-click, or --check / --apply <folder>.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Threading.Tasks;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

[assembly: AssemblyTitle("RGB Fusion Update")]
[assembly: AssemblyProduct("RGB Fusion")]

static class FusionUpdate {
    const string Title = "RGB Fusion Update", Setup = "App/.setup/", Pending = Setup + "git-sync.pending";
    static string root, id;
    static bool ru = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "ru";
    static string T(string en, string russian) { return ru ? russian : en; }
    static string Retry { get { return T("Close RGB Fusion and run this update again.",
        "Закройте RGB Fusion и повторно запустите это обновление."); } }

    sealed class Module {
        internal string Path, Before, After;
        internal string[] Allowed;
        internal byte[] Data;
        internal string Backup { get { return Setup + "fusion-backup-" + id.Substring(0, 16)
            + "/" + Path.Substring(4).Replace('/', '.') + ".bak"; } }
    }

    static string Hash(byte[] bytes) {
        if (bytes == null) return "-";
        using (var h = SHA256.Create()) return BitConverter.ToString(h.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }

    // Reject redirects even in ancestors of the chosen directory.
    static string Local(string name) {
        string path = Path.GetFullPath(Path.Combine(root, name));
        if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase) || name.Contains(":"))
            throw new InvalidDataException(name);
        string p = Path.GetPathRoot(path);
        foreach (string part in path.Substring(p.Length).Split('\\')) {
            p = Path.Combine(p, part);
            try {
                if ((File.GetAttributes(p) & FileAttributes.ReparsePoint) != 0)
                    throw new IOException(T("Linked path: ", "Путь содержит ссылку: ") + p);
            } catch (FileNotFoundException) { break; }
            catch (DirectoryNotFoundException) { break; }
        }
        return path;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct Info {
        public uint Attributes;
        public System.Runtime.InteropServices.ComTypes.FILETIME Created, Access, Write;
        public uint Serial, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
    }
    [DllImport("kernel32.dll")]
    static extern bool GetFileInformationByHandle(Microsoft.Win32.SafeHandles.SafeFileHandle handle, out Info info);
    static void CheckHandle(FileStream file) {
        Info info;
        if (!GetFileInformationByHandle(file.SafeFileHandle, out info) || info.Links != 1)
            throw new IOException(T("Cannot update a linked file: ", "Нельзя обновлять файл со ссылками: ") + file.Name);
    }

    static byte[] Read(string name) {
        string path = Local(name);
        try {
            using (var file = File.OpenRead(path)) {
                CheckHandle(file);
                if (file.Length > (4 << 20)) throw new InvalidDataException(name);
                using (var reader = new BinaryReader(file)) return reader.ReadBytes((int)file.Length);
            }
        } catch (FileNotFoundException) { return null; }
        catch (DirectoryNotFoundException) { return null; }
    }

    static void Require(string name, string expected) {
        if (Hash(Read(name)) != expected)
            throw new IOException(T("File differs from the expected version: ", "Не совпадает версия файла: ") + name);
    }

    // Atomic same-directory writes. Never replace a file when adding a module or creating a marker.
    static void Write(string name, string before, byte[] bytes) {
        string path = Local(name);
        string scratch = name + "." + Guid.NewGuid().ToString("N") + ".tmp";
        string temp = Local(scratch);
        bool created = false;
        try {
            using (var f = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                created = true;
                f.Write(bytes, 0, bytes.Length);
                f.Flush(true);
            }
            Require(scratch, Hash(bytes));
            Require(name, before);
            if (before == "-") File.Move(temp, path);
            else File.Replace(temp, path, null);
            created = false;
            Require(name, Hash(bytes));
        } finally { if (created) File.Delete(Local(scratch)); }
    }

    static byte[] Data(ZipArchive zip, string key) {
        var entry = zip.GetEntry(key);
        if (entry == null || entry.Length > (4 << 20)) throw new InvalidDataException(key);
        using (var reader = new BinaryReader(entry.Open())) return reader.ReadBytes((int)entry.Length);
    }

    static List<Module> Load() {
        var result = new List<Module>();
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        using (var resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("patch"))
        using (var zip = new ZipArchive(resource)) {
            byte[] manifest = Data(zip, "manifest");
            id = Hash(manifest);
            foreach (string row in Encoding.UTF8.GetString(manifest).TrimEnd('\n').Split('\n')) {
                string[] p = row.Split('\t');
                if (p.Length != 3 || !names.Add(p[2])) throw new InvalidDataException(Title);
                string path = p[2];
                if (p[1] == "=") {
                    // Version markers from the original archive, never write targets.
                    Require(path, p[0]);
                    continue;
                }
                if (!Regex.IsMatch(path, @"\AApp/mocap/(?:(?:first_person|retarget)/)?[a-zA-Z_][a-zA-Z_0-9]*\.py\z")
                    || Regex.IsMatch(path, @"(?i)/(runtime_registry|con|aux|prn|nul|com\d|lpt\d)\.py\z")
                    || !Directory.Exists(Path.GetDirectoryName(Local(path)))) throw new InvalidDataException(path);
                byte[] data = Data(zip, path);
                if (Hash(data) != p[1]) throw new InvalidDataException(path);
                var accepted = p[0].Split(',');
                if (accepted.Any(x => x != "-" && !Regex.IsMatch(x, @"\A[a-f0-9]{64}\z")) || accepted.Contains(p[1]))
                    throw new InvalidDataException(path);
                result.Add(new Module { Path = path, Allowed = accepted, After = p[1], Data = data });
            }
        }
        if (result.Count == 0) throw new InvalidDataException(Title);
        return result;
    }

    static byte[] Marker(IEnumerable<Module> todo) {
        return Encoding.ASCII.GetBytes("RGB Fusion Update " + id + "\n" +
            String.Join("\n", todo.Select(x => x.Path + (x.Allowed.Length == 1 ? "" : "\t" + x.Before))) + "\n");
    }

    static void Restore(Module m) {
        string current = Hash(Read(m.Path));
        if (current == m.Before) return;
        Require(m.Path, m.After);
        if (m.Before == "-") File.Delete(Local(m.Path));
        else {
            byte[] original = Read(m.Backup);
            if (Hash(original) != m.Before) throw new InvalidDataException(m.Backup);
            Write(m.Path, m.After, original);
        }
        Require(m.Path, m.Before);
    }

    sealed class Plan {
        public int Checked, Added, Replaced;
        public bool Resume;
        public bool Ready { get { return Added + Replaced > 0; } }
        public string Summary() {
            return String.Format(T("Checked  {0}     /     New  {1}     /     Replacements  {2}",
                "Проверено  {0}     /     Новых  {1}     /     На замену  {2}"), Checked, Added, Replaced);
        }
    }

    static string Update(List<Module> files, bool check, Plan plan) {
        // The v5 launcher refuses to start while git-sync.pending exists. Never adopt another
        // installer's marker. Only modules changed by this transaction participate in rollback.
        byte[] pending = Read(Pending);
        bool resume = pending != null;
        var journal = new Dictionary<string, string>();
        if (resume) {
            var text = Encoding.ASCII.GetString(pending);
            if (!text.StartsWith("RGB Fusion Update " + id + "\n", StringComparison.Ordinal))
                throw new IOException(T("Another update is unfinished. Run the previous installer again to finish it.",
                    "Другое обновление не завершено. Запустите прежний установщик ещё раз."));
            foreach (string line in text.Split('\n').Skip(1)) {
                if (line.Length == 0) continue;
                string[] fields = line.Split('\t');
                journal.Add(fields[0], fields.Length == 2 ? fields[1] : null);
            }
        }
        var todo = new List<Module>();
        foreach (var m in files) {
            string current = Hash(Read(m.Path));
            // Record the actual previous revision. A resumed swap may already have
            // replaced the module, so its original digest must come from the journal.
            if (resume && journal.ContainsKey(m.Path)) {
                m.Before = m.Allowed.Length == 1 ? m.Allowed[0] : journal[m.Path];
            } else if (current == m.After) continue;
            else if (resume) throw new InvalidDataException(m.Path);
            else m.Before = current;
            if (!m.Allowed.Contains(m.Before) || (current != m.After && current != m.Before))
                throw new IOException(T("Missing or modified file: ", "Файл отсутствует или изменён: ") + m.Path);
            todo.Add(m);
        }
        byte[] marker = Marker(todo);
        if (resume && (todo.Count == 0 || !marker.SequenceEqual(pending)))
            throw new IOException(T("A different installation or update is pending.", "Другая установка или обновление не завершены."));
        if (plan != null) {
            plan.Checked = files.Count;
            plan.Added = todo.Count(m => m.Before == "-");
            plan.Replaced = todo.Count - plan.Added;
            plan.Resume = resume;
        }
        if (todo.Count == 0) return T("This update is already installed.", "Это обновление уже установлено.");
        foreach (var m in todo.Where(m => m.Before != "-")) {
            if (resume || Read(m.Backup) != null) Require(m.Backup, m.Before);
            else if (!check) {
                byte[] original = Read(m.Path);
                if (Hash(original) != m.Before) throw new IOException(m.Path);
                Directory.CreateDirectory(Path.GetDirectoryName(Local(m.Backup)));
                Write(m.Backup, "-", original);
            }
        }
        if (check) return T("Compatible. Files to update: ", "Совместимо. Файлов к обновлению: ") + todo.Count;
        if (!resume) Write(Pending, "-", marker);
        try {
            foreach (var m in todo)
                if (Hash(Read(m.Path)) != m.After) Write(m.Path, m.Before, m.Data);
            foreach (var m in files) Require(m.Path, m.After);
            Require(Pending, Hash(marker));
            File.Delete(Local(Pending));
        } catch (Exception error) {
            try {
                foreach (var m in todo.AsEnumerable().Reverse()) Restore(m);
                Require(Pending, Hash(marker));
                File.Delete(Local(Pending));
            } catch (Exception rollback) {
                throw new IOException(Retry + "\n" + error.Message + "\n" + rollback.Message);
            }
            throw new IOException(T("Changes rolled back. ", "Изменения отменены. ") + error.Message);
        }
        return T("Updated. You can start RGB Fusion.", "Обновление установлено. Можно запускать RGB Fusion.");
    }

    static string Run(bool check, Plan plan = null) {
        var files = Load();
        if (check) return Update(files, true, plan);
        // OfflineBootstrap opens the log exclusively before starting Python. The running
        // app locks byte 0 via tools/session_lock.py. Keep both gates for the whole swap.
        using (var log = File.Open(Local(Setup + "offline-launch.log"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None))
        using (var app = File.Open(Local(Setup + "app.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.ReadWrite)) {
            CheckHandle(log);
            CheckHandle(app);
            app.Lock(0, 1);
            return Update(files, false, plan);
        }
    }

    static string Folder(string chosen) {
        string path = Path.GetFullPath(chosen);
        if (File.Exists(path) && String.Equals(Path.GetFileName(path), "RGB Fusion.exe", StringComparison.OrdinalIgnoreCase))
            path = Path.GetDirectoryName(path);
        if (Directory.Exists(path) && !File.Exists(Path.Combine(path, "RGB Fusion.exe"))) {
            var directory = new DirectoryInfo(path);
            if (directory.Name.Equals("App", StringComparison.OrdinalIgnoreCase) && directory.Parent != null &&
                File.Exists(Path.Combine(directory.Parent.FullName, "RGB Fusion.exe")))
                path = directory.Parent.FullName;
            else if (File.Exists(Path.Combine(path, "RGB Fusion", "RGB Fusion.exe")))
                path = Path.Combine(path, "RGB Fusion");
        }
        return path;
    }

    static void SelectRoot(string chosen) {
        root = Path.GetFullPath(chosen).TrimEnd('\\') + "\\";
        if (root.StartsWith(@"\\") || root.IndexOf(':', 2) != -1 ||
            new DriveInfo(Path.GetPathRoot(root)).DriveType == DriveType.Network)
            throw new IOException(T("Choose a local folder.", "Выберите локальную папку."));
    }

    // The full ZIP is only reachable by explicitly opening the separate download dialog.
    // The default path is a local check, followed by a second, explicit install action.
    sealed class Launcher : Form {
        static readonly Color Ink = Color.FromArgb(13, 21, 36);
        static readonly Color Mint = Color.FromArgb(97, 227, 203);
        static readonly Color Soft = Color.FromArgb(190, 205, 223);
        readonly Label title, description, folder, impact, caption;
        readonly Button primary, other, fresh;
        readonly ToolTip tip = new ToolTip();
        string selected;
        bool busy, ready, finished;

        Label TextAt(int y, int h, string text, Color color, int size, bool bold) {
            var label = new Label { Location = new Point(32, y), Size = new Size(636, h),
                Text = text, UseMnemonic = false, AutoEllipsis = true, ForeColor = color,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = new Font("Segoe UI", size, bold ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Pixel) };
            Controls.Add(label);
            return label;
        }

        Button ActionAt(int x, int y, int w, string text, bool main) {
            var b = new Button { Location = new Point(x, y), Size = new Size(w, 44), Text = text,
                BackColor = main ? Mint : Color.FromArgb(33, 48, 71), ForeColor = main ? Ink : Soft,
                FlatStyle = FlatStyle.Flat, Cursor = Cursors.Hand, UseMnemonic = false,
                Font = new Font("Segoe UI", 15, FontStyle.Bold, GraphicsUnit.Pixel) };
            b.FlatAppearance.BorderSize = 0;
            Controls.Add(b);
            return b;
        }

        internal Launcher() {
            Text = "RGB Fusion   ·   " + VersionLabel();
            BackColor = Ink;
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            StartPosition = FormStartPosition.CenterScreen;
            AutoScaleDimensions = new SizeF(96, 96);
            AutoScaleMode = AutoScaleMode.Dpi;
            ClientSize = new Size(700, 430);
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            AllowDrop = true;
            TextAt(20, 42, "RGB FUSION     /     " + VersionLabel(), Mint, 18, true);
            title = TextAt(78, 42, "", Color.White, 25, true);
            description = TextAt(125, 62, "", Soft, 16, false);
            folder = TextAt(197, 34, "", Color.White, 15, false);
            impact = TextAt(232, 32, "", Mint, 15, true);
            primary = ActionAt(32, 283, 258, "", true);
            other = ActionAt(302, 283, 206, T("Another folder…", "Другая папка…"), false);
            Controls.Add(new Panel { Location = new Point(32, 350), Size = new Size(636, 1),
                                     BackColor = Color.FromArgb(44, 64, 86) });
            caption = TextAt(367, 44, "", Soft, 15, false);
            fresh = ActionAt(348, 367, 320, T("Download base ZIP  ·  68.36 GB…", "Скачать базовый ZIP  ·  68,36 ГБ…"), false);
            primary.Click += delegate {
                if (busy) return;
                if (finished) Close();
                else if (ready) Execute(selected, true);
                else Browse();
            };
            other.Click += delegate { Browse(); };
            fresh.Click += delegate {
                using (var window = new RGBFusion.DownloadWindow()) {
                    window.ShowDialog(this);
                    if (window.Completed) {
                        Initial();
                        title.Text = T("Extract the verified ZIP", "Распакуйте проверенный ZIP");
                        description.Text = T("Then select the extracted RGB Fusion folder here to finish updating.",
                            "Затем выберите здесь распакованную папку RGB Fusion для установки обновления.");
                    }
                }
            };
            DragEnter += delegate(object sender, DragEventArgs e) {
                if (!busy && e.Data.GetDataPresent(DataFormats.FileDrop)) e.Effect = DragDropEffects.Copy;
            };
            DragDrop += delegate(object sender, DragEventArgs e) {
                var files = e.Data.GetData(DataFormats.FileDrop) as string[];
                if (!busy && files != null && files.Length == 1) Execute(files[0], false);
            };
            FormClosing += delegate(object sender, FormClosingEventArgs e) { e.Cancel = busy; };
            AcceptButton = primary;
            Initial();
            Shown += delegate {
                string near = AppDomain.CurrentDomain.BaseDirectory;
                try { SelectRoot(near); }
                catch (IOException) { return; }
                catch (UnauthorizedAccessException) { return; }
                if (File.Exists(Path.Combine(near, "RGB Fusion.exe")) ||
                    File.Exists(Path.Combine(near, "RGB Fusion", "RGB Fusion.exe"))) Execute(near, false);
            };
        }

        void Initial() {
            ready = finished = false;
            selected = null;
            title.Text = T("Update an existing copy", "Обновить установленную копию");
            description.Text = T("Close Fusion and select the folder with RGB Fusion.exe and App.\r\nYou can also drop the folder here. No full download is needed.",
                "Закройте Fusion и выберите папку с RGB Fusion.exe и App.\r\nМожно перетащить её в это окно. Скачивать архив заново не нужно.");
            tip.SetToolTip(folder, "");
            folder.Text = T("Projects, settings and models stay in place.", "Проекты, настройки и модели останутся на месте.");
            impact.Text = T("Offline update   ·   Check files first", "Обновление без интернета   ·   Сначала проверим файлы");
            primary.Text = T("Select folder…", "Выбрать папку…");
            other.Visible = false;
            ShowDownload(true);
        }

        void ShowDownload(bool active) {
            fresh.Visible = fresh.Enabled = active;
            caption.Width = active ? fresh.Left - caption.Left - 8 : folder.Width;
            caption.Text = active ? T("First installation on this PC?", "Устанавливаете впервые?")
                : T("The update is included. No new download is needed.", "Обновление уже в этом файле. Скачивать архив заново не нужно.");
        }

        void Browse() {
            using (var dialog = new FolderBrowserDialog()) {
                dialog.ShowNewFolderButton = false;
                dialog.Description = T("Choose the folder containing RGB Fusion.exe", "Выберите папку с RGB Fusion.exe");
                if (dialog.ShowDialog(this) == DialogResult.OK) Execute(dialog.SelectedPath, false);
            }
        }

        void ShowPath(string path) {
            folder.Text = path;
            tip.SetToolTip(folder, path);
        }

        async void Execute(string path, bool install) {
            if (busy || (install && (!ready || selected != path))) return;
            ready = finished = false;
            busy = true;
            primary.Enabled = other.Enabled = false;
            ShowDownload(false);
            primary.Text = T("Please wait…", "Подождите…");
            title.Text = install ? T("Installing update…", "Устанавливаем обновление…")
                                 : T("Checking application files…", "Проверяем файлы программы…");
            description.Text = install ? T("Keep Fusion closed during installation.", "Не запускайте Fusion до завершения установки.")
                                       : T("Comparing checksums. No files are being changed.", "Сверяем контрольные суммы. Файлы пока остаются без изменений.");
            impact.Text = "";
            tip.SetToolTip(description, "");
            ShowPath(path);
            try {
                var plan = new Plan();
                await Task.Run(delegate {
                    SelectRoot(path);
                    if (!install) SelectRoot(Folder(path));
                    if (!File.Exists(Path.Combine(root, "RGB Fusion.exe")))
                        throw new IOException(T("Choose the extracted folder containing RGB Fusion.exe and App.",
                            "Выберите распакованную папку с RGB Fusion.exe и App."));
                    Run(!install, plan);
                });
                selected = root;
                ShowPath(selected);
                other.Visible = true;
                if (install || !plan.Ready) {
                    finished = true;
                    title.Text = "RGB Fusion " + VersionLabel() +
                        (install && plan.Ready ? T(" installed", " установлена") : T(" is up to date", " уже установлена"));
                    description.Text = T("Open RGB Fusion.exe in the folder below.\r\nYour projects, settings and models are unchanged.",
                        "Откройте RGB Fusion.exe в указанной папке.\r\nПроекты, настройки и модели остались на месте.");
                    primary.Text = T("Done", "Готово");
                } else {
                    ready = true;
                    title.Text = plan.Resume ? T("Resume the interrupted update", "Продолжить прерванное обновление")
                                             : T("Ready to update", "Можно установить обновление");
                    description.Text = T("Close Fusion before installing. Only the files that need updating will change.\r\nPrevious versions of replaced files are saved in App\\.setup.",
                        "Закройте Fusion. Обновятся только нужные файлы программы.\r\nКопии заменяемых файлов сохранятся в App\\.setup.");
                    primary.Text = T("Install ", "Установить ") + VersionLabel();
                }
                impact.Text = plan.Summary();
            } catch (Exception ex) {
                title.Text = install ? T("Could not finish the update", "Не удалось завершить обновление")
                                     : T("Check the selected folder", "Проверьте выбранную папку");
                description.Text = ex.Message;
                tip.SetToolTip(description, ex.Message);
                impact.Text = install ? Retry : T("No changes were made.", "Проверка ничего не изменила.");
                primary.Text = T("Select folder…", "Выбрать папку…");
                other.Visible = false;
            } finally {
                primary.Enabled = other.Enabled = true;
                busy = false;
            }
        }

        protected override void Dispose(bool disposing) {
            if (disposing) tip.Dispose();
            base.Dispose(disposing);
        }
    }

    static void WaitForExit(string value) {
        int pid;
        if (!Int32.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out pid) || pid <= 0 ||
            pid == Process.GetCurrentProcess().Id) throw new ArgumentException(Title);
        Process app;
        try { app = Process.GetProcessById(pid); }
        catch (ArgumentException) { return; } // The GUI closed before this process started.
        using (app) {
            if (!app.WaitForExit(60000)) throw new IOException(Retry);
        }
        // Run() always acquires both application locks after the wait.
    }

    static string VersionLabel() {
        using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("version"))
        using (var reader = new StreamReader(stream)) return reader.ReadToEnd();
    }

    [STAThread]
    static int Main(string[] args) {
        bool gui = args.Length == 0;
        bool afterExit = args.Length == 3 && args[0] == "--after-exit";
        try {
            if (gui) {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                System.Net.ServicePointManager.SecurityProtocol = System.Net.SecurityProtocolType.Tls12;
                using (var window = new Launcher()) Application.Run(window);
                return 0;
            }
            if (afterExit) WaitForExit(args[2]);
            else {
                if (args.Length != 2 || (args[0] != "--check" && args[0] != "--apply")) return 2;
                Console.SetOut(new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true });
                Console.SetError(new StreamWriter(Console.OpenStandardError(), new UTF8Encoding(false)) { AutoFlush = true });
            }
            SelectRoot(args[1]);
            bool check = args[0] == "--check";
            var preview = new Plan();
            string message = Run(check, preview);
            if (check) Console.WriteLine(preview.Summary());
            if (!afterExit) Console.WriteLine(message);
            return 0;
        } catch (Exception error) {
            string message = T("Update failed. Select the extracted RGB Fusion 5.0.0 folder.",
                "Сбой обновления. Выберите папку распакованной RGB Fusion 5.0.0.") + "\n" + Retry + "\n\n" + error.Message;
            if (gui || afterExit) MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            else Console.Error.WriteLine(message);
            return 1;
        }
    }
}
