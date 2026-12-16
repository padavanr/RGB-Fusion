// First-run dialog for the Windows ZIP. The normal checkout launcher
// continues to use its original entrypoint and installation directory.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Windows.Forms;
using System.Reflection;

[assembly: AssemblyTitle("RGB Fusion")]
[assembly: AssemblyProduct("RGB Fusion")]
[assembly: AssemblyFileVersion("5.0.0.1")]
[assembly: AssemblyInformationalVersion("5.0.0-beta.1")]
[assembly: AssemblyVersion("5.0.0.1")]

static class BetaBootstrap
{
    internal const string Title = "RGB Fusion";
    static readonly Color Subtle = Color.FromArgb(187, 200, 219);
    static readonly Color Ice = Color.FromArgb(100, 222, 214);
    static readonly Color White = Color.FromArgb(243, 247, 252);

    static Label TextAt(Form form, string text, int x, int y, int width, int height,
                        float size, Color colour, bool bold = false)
    {
        var label = new Label {
            Location = new Point(x, y), Size = new Size(width, height), Text = text,
            Font = new Font("Segoe UI", size, bold ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Pixel),
            ForeColor = colour, BackColor = Color.Transparent, UseMnemonic = false,
            TextAlign = ContentAlignment.MiddleLeft
        };
        form.Controls.Add(label);
        return label;
    }

    static Button Action(Form form, string caption, int x, int width, DialogResult result)
    {
        bool primary = result == DialogResult.OK;
        var btn = new Button {
            DialogResult = result, Text = caption, Location = new Point(x, 336), Size = new Size(width, 43),
            BackColor = primary ? Ice : Color.FromArgb(34, 47, 68),
            ForeColor = primary ? Color.FromArgb(10, 25, 37) : White, FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI", 15f, FontStyle.Bold, GraphicsUnit.Pixel), Cursor = Cursors.Hand
        };
        btn.FlatAppearance.BorderSize = 0;
        form.Controls.Add(btn);
        return btn;
    }

    internal static Form Dialog(bool ru)
    {
        var form = new Form {
            Text = Title, StartPosition = FormStartPosition.CenterScreen,
            ClientSize = new Size(640, 409), FormBorderStyle = FormBorderStyle.FixedDialog,
            MaximizeBox = false, MinimizeBox = false, BackColor = Color.FromArgb(13, 21, 36),
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath)
        };
        form.Controls.Add(new PictureBox {
            Location = new Point(32, 27), Size = new Size(45, 45),
            Image = form.Icon.ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom
        });
        TextAt(form, "RGB Fusion", 89, 29, 175, 40, 23f, White, true);
        TextAt(form, ru ? "Первый запуск" : "First launch", 30, 93, 580, 40, 28f, White, true);
        TextAt(form, ru ? "Установщик скачает и проверит компоненты в папке App. Откроется окно с ходом установки."
                        : "Setup will download and verify the components in the App folder. A console window will show the installation progress.",
                        31, 139, 577, 56, 16f, Subtle);
        TextAt(form, ru ? "Windows x64     /     NVIDIA     /     35 ГБ свободного места"
                        : "Windows x64     /     NVIDIA     /     35 GB free disk space",
                        31, 204, 577, 33, 16f, Ice, true);
        TextAt(form, ru ? "Модели ExMR и FlowHMR устанавливаются отдельно. Для некоторых файлов нужна регистрация. Условия использования указаны в инструкции."
                        : "Set up ExMR and FlowHMR separately in Model Manager. Some files require a provider account. See Start here.txt for usage restrictions.",
                        31, 242, 577, 71, 15f, Subtle);
        form.CancelButton = Action(form, ru ? "Закрыть" : "Close", 269, 126, DialogResult.Cancel);
        form.AcceptButton = Action(form, ru ? "Установить" : "Install components", 407, 200, DialogResult.OK);
        return form;
    }

    internal static bool Complete(string root)
    {
        return File.Exists(Path.Combine(root, "runtime", "python.exe"))
            && File.Exists(Path.Combine(root, "SETUP_RECEIPT.json"))
            && File.Exists(Path.Combine(root, ".setup", "git-runtime-state.json"))
            && File.Exists(Path.Combine(root, "runtime_gui", "PySide6", "__init__.py"))
            && !File.Exists(Path.Combine(root, ".setup", "git-sync.pending"));
    }

    internal static int Prepare(string root)
    {
        bool ru = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "ru";
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        if (root.StartsWith(@"\\", StringComparison.Ordinal)) {
            MessageBox.Show(ru ? "Распакуйте RGB Fusion на локальный диск. Установка из сетевой папки не поддерживается."
                               : "Extract RGB Fusion to a local drive. Setup from a network share is unsupported.",
                            Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        if (!File.Exists(Path.Combine(root, "install.cmd")) ||
            !File.Exists(Path.Combine(root, "launch_source.py"))) {
            MessageBox.Show(ru ? "Распакуйте архив целиком. Папка App должна быть рядом с RGB Fusion.exe."
                               : "Extract the complete ZIP first. Keep the App folder next to RGB Fusion.exe.",
                            Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        if (Complete(root)) return 0;
        using (var dialog = Dialog(ru))
            if (dialog.ShowDialog() != DialogResult.OK) return 2;
        try {
            var process = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "cmd.exe")) {
                WorkingDirectory = root, UseShellExecute = false, Arguments = "/d /c install.cmd"
            };
            process.EnvironmentVariables["RGB_FUSION_SETUP_UI"] = "1";
            using (var setup = Process.Start(process)) {
                setup.WaitForExit();
                if (setup.ExitCode == 0 && Complete(root)) return 0;
            }
        }
        catch (System.ComponentModel.Win32Exception e) {
            MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        MessageBox.Show(ru ? @"Установка не завершена. Запустите App\install.cmd для повторной попытки и просмотра ошибок."
                           : @"Installation did not finish. Run App\install.cmd to retry and inspect the setup messages.",
                        Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
