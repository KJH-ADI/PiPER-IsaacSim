const {spawn} = require('node:child_process');
const path = require('node:path');
const env = {...process.env, QT_QPA_PLATFORM:'xcb', LIBGL_ALWAYS_SOFTWARE:'1', OPENBLAS_NUM_THREADS:'1', OMP_NUM_THREADS:'1', PYTHONNOUSERSITE:'1'};
for (const k of ['PYTHONPATH','PYTHONHOME','CONDA_PREFIX','VIRTUAL_ENV']) delete env[k];
env.PATH = path.join(process.env.HOME,'.local/share/piper-window/usr/bin')+':'+env.PATH;
const child = spawn('xvfb-run', ['-a','-s','-screen 0 1920x1200x24 -nolisten tcp','/opt/isaacsim/current/python.sh','-B','-u','vscode_view.py',...process.argv.slice(2)], {
  cwd:path.resolve(__dirname,'..','src'),env,stdio:['pipe','inherit','inherit']
});
child.on('error',err=>{console.error(err);process.exitCode=1});
child.on('exit',code=>process.exit(code ?? 1));
for (const sig of ['SIGTERM','SIGINT']) process.once(sig,()=>child.stdin.end());
