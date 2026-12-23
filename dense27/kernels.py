from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,subprocess,re,shutil
here=Path(__file__).resolve().parent
out=here/'build'
out.mkdir(exist_ok=True)
home=Path(os.getenv('K200_HOME',Path.home()/'k200'))
vendor=Path(os.getenv('K200_KL1_VENDOR',home/'dual/src/llama/vendor/KunlunK200'))
xtdk=Path(os.getenv('XTDK_DIR',home/'sdk/xtdk/xtdk-llvm15-ubuntu1604_x86_64'))
env=dict(os.environ,XTDK_DIR=str(xtdk),LD_LIBRARY_PATH=str(xtdk/'shlib')+':'+str(xtdk/'lib'))
shutil.copyfile(vendor/'kernels/fp16-device.h',out/'fp16-device.h')
names='token rms add glu conv decay delta gate rope attn attnb pick zero unpack'.split()
prefill='rmsb addb convb decayb deltab gateb convv deltav'.split()
names+=prefill+['top','top_reduce','defer','commit','filter','mixgate','norms','norm_apply','ropeb','attnh','ropeh','joinh','deltap','deferp','commitp','deltaw','merge','segments','collect','attnh16','filterh','mixgateh','gdnjoin','decayh','deltah','deferh','commith','npack','nfinish','ndelta','ndefer','verifyh','replayh']
names+=['mtpcat','mtpkv','ffnadd','resnorm']
names+=['kvbf','kvq8','draftbf','segmentsbf']
def build(name):
    code=out/f'd27_{name}.xpu'
    source='prefill.inc' if name in prefill else ('unpack.inc' if name=='unpack' else 'ops.inc')
    if name in ('draftbf','segmentsbf'):source='draft_bf16.inc'
    if name=='kvbf':source='kv_bf16.inc'
    if name=='kvq8':source='kv_q8.inc'
    if name in ('mtpcat','mtpkv'):
        source='mtp_cache.inc'
    if name in ('filterh','mixgateh','gdnjoin'):
        source='gdn_channels.inc'
    if name in ('deltah','deferh','commith'):
        source='gdn_delta.inc'
    if name in ('npack','nfinish'):
        source='gdn_packed.inc'
    if name in ('ndelta','ndefer'):
        source='gdn_packets.inc'
    if name in ('verifyh','replayh'):
        source='gdn_long.inc'
    if name=='decayh':
        source='gdn_params.inc'
    if name=='deltaw':
        source='wide_state.inc'
    if name=='merge':
        source='unpack.inc'
    if name in ('top','top_reduce'):
        source='top.inc'
    if name in ('deltap','deferp','commitp'):
        source='delta_tuned.inc'
    if name in ('defer','commit'):
        source='defer.inc'
    if name in ('filter','mixgate'):
        source='fast.inc'
    if name in ('norms','norm_apply','resnorm'):
        source='norm.inc'
    if name in ('ropeb','ropeh','joinh'):
        source='rope_batch.inc'
    code.write_text(f'#define OP_{name}\n#include "../{source}"\n')
    with code.with_suffix('.log').open('w') as log:
        result=subprocess.run(['bash',vendor/'cmake/compile-native.sh',code,out],env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        print(code.with_suffix('.log').read_text()[-1500:])
        result.check_returncode()
    resource=xtdk/'lib/clang/10.0.1'
    assembly=subprocess.check_output([xtdk/'bin/clang-10','-std=c++11','-O2','-fno-builtin','-mcpu=xpu','--xpu-device-only','-resource-dir',resource,'-I'+str(resource/'include'),'-I'+str(out/'stubs'),'-I'+str(out),'-S',code,'-o','-'],env=env,text=True)
    code.with_suffix('.s').write_text(assembly)
    frames=list(map(int,re.findall(r'addi\s+sp,\s*sp,\s*-(\d+)',assembly)))
    limit=int(re.search(r'addi\s+sp,\s*zero,\s*(\d+)',assembly)[1])
    entry=code.with_suffix('.entry').read_text().strip()
    data=code.with_suffix('.bin').read_bytes()
    padded=((len(data)+255)//256+1)*256
    print(name,entry,len(data),padded,frames,limit,flush=True)
    # Keep deployment within the budgets exercised on this card. Oversized
    # experimental images should never be picked up by the normal runner.
    if (not frames or sum(frames)>=limit or sum(frames)>13*1024 or
            padded>8192 or entry!='d27_'+name):
        raise RuntimeError(name)
    return f'static const unsigned char blob_{name}[{padded}]={{'+','.join(map(str,data))+'};\n'
with ThreadPoolExecutor(max_workers=4) as pool:
    entries=list(pool.map(build,names))
(out/'images.h').write_text(''.join(entries))
