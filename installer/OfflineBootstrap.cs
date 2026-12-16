// RGB Fusion offline edition. No installation or network bootstrap.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;
using System.Linq;

[assembly: AssemblyTitle("RGB Fusion")]
[assembly: AssemblyProduct("RGB Fusion")]
[assembly: AssemblyFileVersion("5.0.0.1")]
[assembly: AssemblyInformationalVersion("5.0.0-beta.1")]
[assembly: AssemblyVersion("5.0.0.1")]

static class OfflineBootstrap {
    const string Title = "RGB Fusion";
    static readonly Color Ink=Color.FromArgb(13,21,36);
    static readonly Color Bright=Color.FromArgb(90,227,210);
    static bool Russian;

    internal static bool UseRussian(string root) {
        // Match Qt's config/language.ini. A fresh copy always opens in English.
        string path=Path.Combine(root,"config","language.ini");
        try {
            if (!File.Exists(path)) return false;
            bool general=false;
            foreach (string line in File.ReadLines(path,Encoding.UTF8)) {
                string text=line.Trim();
                if (text.StartsWith("[")) {
                    general=text=="[General]";
                    continue;
                }
                int sep=text.IndexOf('=');
                if (general && sep>0 && text.Substring(0,sep).Trim()=="language")
                    return text.Substring(sep+1).Trim()=="ru";
            }
        } catch (IOException) {
        } catch (UnauthorizedAccessException) {
        }
        return false;
    }

    static string T(string en, string ru) { return Russian ? ru : en; }

    internal static void Offline(string root) {
        string cache=Path.Combine(root,"cache");
        var pairs=new string[,] {
            {"RGB_MOCAP_DATA",root},{"TORCH_HOME",Path.Combine(cache,"torch")},
            {"HF_HOME",Path.Combine(cache,"huggingface")},{"HF_HUB_OFFLINE","1"},
            {"HF_HUB_DISABLE_TELEMETRY","1"},{"TRANSFORMERS_OFFLINE","1"},
            {"YOLO_AUTOINSTALL","false"},{"YOLO_OFFLINE","true"},
            {"YOLO_CONFIG_DIR",Path.Combine(cache,"ultralytics")},
            {"PIP_NO_INDEX","1"},{"PIP_DISABLE_PIP_VERSION_CHECK","1"},
            {"WANDB_MODE","disabled"},{"NO_ALBUMENTATIONS_UPDATE","1"},
            {"PYTHONDONTWRITEBYTECODE","1"},{"PYTHONIOENCODING","utf-8"}};
        for(int i=0;i<pairs.GetLength(0);i++)Environment.SetEnvironmentVariable(pairs[i,0],pairs[i,1]);
        foreach(string key in new string[]{"PYTHONHOME","PYTHONPATH","QT_PLUGIN_PATH","QML2_IMPORT_PATH","RGB_MOCAP_MOSE3_SOURCE"})
            Environment.SetEnvironmentVariable(key,null);
    }

    static Label Caption(Form window,string text,int x,int y,int width,int h,float size,Color color,bool bold) {
        var label=new Label{Location=new Point(x,y),Size=new Size(width,h),Text=text,UseMnemonic=false,
            ForeColor=color,TextAlign=ContentAlignment.MiddleLeft,
            Font=new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Pixel)};
        window.Controls.Add(label);
        return label;
    }

    internal static Form Window(bool ru, out Action<int,string> update) {
        var window=new Form{BackColor=Ink,FormBorderStyle=FormBorderStyle.FixedSingle,
            MaximizeBox=false,ControlBox=false,StartPosition=FormStartPosition.CenterScreen,
            Text=Title,ClientSize=new Size(650,284),Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath)};
        window.Controls.Add(new PictureBox{Location=new Point(32,26),Size=new Size(46,46),
            Image=window.Icon.ToBitmap(),SizeMode=PictureBoxSizeMode.Zoom});
        Caption(window,"RGB Fusion",91,26,174,44,23,Color.White,true);
        var label=Caption(window,ru?"Подготовка приложения":"Preparing RGB Fusion",32,93,522,38,21,Color.White,true);
        var pct=Caption(window,"0%",556,93,62,38,18,Bright,true);
        pct.TextAlign=ContentAlignment.MiddleRight;
        var track=new Panel{Location=new Point(32,152),Size=new Size(586,6),BackColor=Color.FromArgb(41,58,81)};
        var fill=new Panel{Location=Point.Empty,Size=new Size(0,6),BackColor=Bright};
        window.Controls.Add(track);track.Controls.Add(fill);
        Caption(window,ru?"Файлы проверяются на этом компьютере. Первый запуск может занять несколько минут.":
            "Checking files on this computer. The first launch can take several minutes.",
            32,176,586,67,16,Color.FromArgb(184,200,220),false);
        update=delegate(int percent,string text) {
            fill.Width=track.Width*Math.Max(0,Math.Min(100,percent))/100;
            pct.Text=percent+"%"; label.Text=text;
        };
        return window;
    }

    internal static int Prepare(string root,string[] args) {
        Russian=UseRussian(root);
        bool silent=args.Contains("--check-offline") || args.Any(a=>a.StartsWith("--smoke-"));
        bool force=args.Contains("--verify-offline");
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        string error="", optional="", log=Path.Combine(root,".setup","offline-launch.log");
        try {
            Offline(root);
            string python=Path.Combine(root,"runtime","python.exe");
            string prepare=Path.Combine(root,"tools","prepare_offline.py");
            if (!File.Exists(python) || !File.Exists(prepare) || !File.Exists(Path.Combine(root,".setup","offline-weights.json")))
                throw new IOException(T("Extract the entire ZIP into a new local folder. Keep App next to RGB Fusion.exe.",
                    "Распакуйте архив целиком в новую локальную папку. Оставьте папку App рядом с RGB Fusion.exe."));
            var info=new ProcessStartInfo(python) {
                WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,
                RedirectStandardError=true,RedirectStandardOutput=true,
                StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8,
                Arguments="-I -B -X utf8 -u tools\\prepare_offline.py"+(force?" --verify":"")
            };
            Action<int,string> update;
            using(var window=Window(Russian,out update))
            using(var writer=new StreamWriter(log,false,new UTF8Encoding(false)))
            using(var child=new Process{StartInfo=info}) {
                int percent=0;string message="";
                object gate=new object();
                writer.AutoFlush=true;
                DataReceivedEventHandler line=delegate(object _, DataReceivedEventArgs ev) {
                    if(ev.Data==null)return;
                    lock(gate) {
                        try { writer.WriteLine(ev.Data); } catch(IOException){}
                        var fields=ev.Data.Split('\t');
                        if(fields.Length==4 && fields[0]=="P") {
                            int.TryParse(fields[1],out percent);message=fields[Russian?3:2];
                        }
                        if(fields.Length>=2 && fields[0]=="ERROR")error=fields[1];
                        if(fields.Length>=2 && fields[0]=="OPTIONAL")optional=fields[1];
                    }
                };
                child.OutputDataReceived+=line;child.ErrorDataReceived+=line;
                child.Start();child.BeginOutputReadLine();child.BeginErrorReadLine();
                int shown=-1;
                while(!child.WaitForExit(60)) {
                    if(silent)continue;
                    lock(gate) {
                        if(percent>0 && shown!=percent) {
                            update(percent,message);shown=percent;
                            if(!window.Visible)window.Show();
                        }
                    }
                    Application.DoEvents();
                }
                child.WaitForExit();
                window.Hide();
                if (child.ExitCode!=0) throw new IOException(error+"\n"+log);
            }
            if(optional!="" && !silent)
                MessageBox.Show(T("Single-camera capture is ready. MAMMA could not verify this GPU or its runtime. See App\\.setup\\offline-mamma.log.",
                    "Можно работать с одной камерой. Проверка MAMMA на этой видеокарте не завершилась. Подробности в App\\.setup\\offline-mamma.log."),
                    Title,MessageBoxButtons.OK,MessageBoxIcon.Information);
            return 0;
        } catch(Exception e) {
            if(!silent) MessageBox.Show(T("Could not open this copy. ","Не удалось открыть приложение. ")+e.Message,
                Title,MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
