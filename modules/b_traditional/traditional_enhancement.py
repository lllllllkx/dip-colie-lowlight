from pathlib import Path
import csv, time, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 一、实验路径和候选参数：开发集用于选择参数，测试集用于最终比较。
PROJECT_ROOT=Path(__file__).resolve().parents[2]
DATA=PROJECT_ROOT/'data'
ROOT=PROJECT_ROOT/'results'
OUT=ROOT/'B_traditional'/('B传统增强结果_'+time.strftime('%Y%m%d_%H%M%S'))
GAMMAS=[0.10,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8]
CLIPS=[1.0,2.0,3.0,4.0,6.0,8.0]
GRIDS=[2,4,8,16]
STRENGTHS=[0.4,0.7,1.0]

# 二、公共图像处理：读取彩色图片，并在 RGB 与 HSV 之间转换。
# 四种增强方法都只调整 HSV 的 V（明暗）通道，再与原 H、S 通道合并。
def load(p):
    with Image.open(p) as im: return np.asarray(im.convert('RGB')).copy()

def hsvparts(rgb):
    im=Image.fromarray(rgb,'RGB').convert('HSV')
    return im.split()

def merge(h,s,v):
    return np.asarray(Image.merge('HSV',(h,s,Image.fromarray(np.asarray(v,dtype=np.uint8)))).convert('RGB')).copy()

# 三、方法 1：Gamma 校正。
# g 是 Gamma 参数；将 0～255 的亮度换算到 0～1，计算 V 的 g 次方后转回。
def gamma(hsv,g):
    h,s,v=hsv
    lut=np.array([int(255*(i/255)**g) for i in range(256)],dtype=np.uint8)
    return merge(h,s,lut[np.asarray(v)])

# 四、方法 2：全局直方图均衡化（HE）。
# 使用整张 V 通道的亮度分布调整对比度。
def he(hsv):
    h,s,v=hsv
    return merge(h,s,cv2.equalizeHist(np.asarray(v)))

# 五、方法 3：限制对比度的自适应直方图均衡化（CLAHE）。
# clip 控制对比度限制，grid 指图像被划分的行数和列数。
def clahe(hsv,clip,grid):
    h,s,v=hsv
    return merge(h,s,cv2.createCLAHE(clipLimit=clip,tileGridSize=(grid,grid)).apply(np.asarray(v)))

# 六、方法 4：V 通道多尺度 Retinex（MSR）对照。
# 用三个高斯尺度分别计算对数差并取平均，再按每张图的百分位拉伸。
# 这是本实验的简化实现，不等同于复现某篇论文的完整 Retinex 方法。
def retinex_base(v):
    x=np.asarray(v,dtype=np.float32)/255.0
    # MSR on V: mean of three log ratios; 1st and 99th percentile contrast stretch.
    eps=1/255
    r=sum(np.log(x+eps)-np.log(cv2.GaussianBlur(x,(0,0),sigmaX=s)+eps) for s in (3,15,45))/3
    lo,hi=np.percentile(r,[1,99])
    return np.clip((r-lo)/max(float(hi-lo),1e-6),0,1)

# 将 Retinex 结果与原 V 通道按 strength 混合后转回 RGB。
def retinex(hsv,base,strength):
    h,s,v=hsv
    old=np.asarray(v,dtype=np.float32)/255
    return merge(h,s,np.rint(np.clip((1-strength)*old+strength*base,0,1)*255))

# 七、评价指标：与正常光参考图比较 PSNR、SSIM，并统计灰度均值和熵等。
# 本实现的 SSIM 为 RGB 三通道平均；与组员 D 汇总前应确认计算口径。
def metrics(out,gt):
    a=out.astype(np.float64); b=gt.astype(np.float64)
    mse=float(np.mean((a-b)**2)); psnr=99.0 if mse==0 else 10*np.log10(255**2/mse)
    # Standard 11x11 Gaussian-window SSIM, computed on RGB channels, excluding a 5px border.
    mu1=cv2.GaussianBlur(a,(11,11),1.5);mu2=cv2.GaussianBlur(b,(11,11),1.5)
    v1=cv2.GaussianBlur(a*a,(11,11),1.5)-mu1*mu1
    v2=cv2.GaussianBlur(b*b,(11,11),1.5)-mu2*mu2
    v12=cv2.GaussianBlur(a*b,(11,11),1.5)-mu1*mu2
    ssim=((2*mu1*mu2+6.5025)*(2*v12+58.5225))/((mu1**2+mu2**2+6.5025)*(v1+v2+58.5225))
    gray=cv2.cvtColor(out,cv2.COLOR_RGB2GRAY)
    hist=np.bincount(gray.ravel(),minlength=256); probs=hist[hist>0]/gray.size
    return float(psnr),float(np.mean(ssim[5:-5,5:-5])),float(gray.mean()),float(-np.sum(probs*np.log2(probs))),float(np.mean(gray>=250)),float(np.mean(gray<=5))

# 八、数据读取与 CSV 输出：根据同名文件配对 low 暗图和 high 参考图。
def pairs(split):
    split_root = DATA/'dev' if split == '开发图' else DATA
    low=split_root/'low'; high=split_root/'high'
    files=sorted(low.glob('*.png'),key=lambda p:int(p.stem))
    if not files: raise RuntimeError('No PNG images: '+str(low))
    if {p.name for p in files}!={p.name for p in high.glob('*.png')}: raise RuntimeError('Pair filename mismatch: '+split)
    return [(p,high/p.name) for p in files]

def csvout(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# 九、主流程：先在开发集比较候选参数，再用选定参数处理开发集和测试集。
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    dev=pairs('开发图'); test=pairs('测试图')
    # 记录开发集上每组候选参数的 PSNR 和 SSIM。
    candidates={**{f'gamma_{g}':[] for g in GAMMAS},**{f'clahe_{c}_{g}':[] for c in CLIPS for g in GRIDS},**{f'msr_v_{s}':[] for s in STRENGTHS},'he':[]}
    for i,(p,ref) in enumerate(dev):
        x=load(p); target=load(ref); hsv=hsvparts(x)
        if x.shape!=target.shape: raise ValueError('size mismatch '+p.name)
        def run(k,im): candidates[k].append(metrics(im,target)[:2])
        for g in GAMMAS:run(f'gamma_{g}',gamma(hsv,g))
        run('he',he(hsv))
        for c in CLIPS:
            for grid in GRIDS:run(f'clahe_{c}_{grid}',clahe(hsv,c,grid))
        base=retinex_base(hsv[2])
        for s in STRENGTHS:run(f'msr_v_{s}',retinex(hsv,base,s))
        print('开发集',i+1,'/',len(dev),p.name,flush=True)
    records=[]
    for method,vals in candidates.items():
        v=np.array(vals);records.append({'method':method,'images':len(v),'mean_psnr_db':round(v[:,0].mean(),5),'mean_ssim':round(v[:,1].mean(),5),'std_psnr_db':round(v[:,0].std(),5)})
    csvout(OUT/'开发集_参数比较.csv',records)
    # 分别选取开发集平均 PSNR 最高的 Gamma、CLAHE 和 Retinex 候选参数。
    def best(prefix):return max((r for r in records if r['method'].startswith(prefix)),key=lambda r:r['mean_psnr_db'])
    bg=best('gamma_');bc=best('clahe_');br=best('msr_v_')
    g=float(bg['method'].split('_')[1]);_,c,grid=bc['method'].split('_');c=float(c);grid=int(grid);s=float(br['method'].split('_')[-1])
    print('SELECTED',bg,bc,br,flush=True)
    # 用选定参数生成各方法结果，并记录每张图的指标。
    rows=[]
    for split,files in [('开发集',dev),('测试集',test)]:
        for i,(p,ref) in enumerate(files):
            x=load(p);target=load(ref); hsv=hsvparts(x);base=retinex_base(hsv[2])
            outputs={'原图':x,'Gamma':gamma(hsv,g),'全局HE':he(hsv),'CLAHE':clahe(hsv,c,grid),'MSR_Retinex':retinex(hsv,base,s)}
            for method,out in outputs.items():
                psnr,ssim,brightness,entropy,bright,dark=metrics(out,target)
                rows.append({'split':split,'image':p.name,'method':method,'psnr_db':psnr,'ssim_rgb':ssim,'gray_mean':brightness,'entropy_bits':entropy,'bright_fraction_ge250':bright,'dark_fraction_le5':dark})
                folder=OUT/split/method;folder.mkdir(parents=True,exist_ok=True);Image.fromarray(out).save(folder/p.name)
            print(split,i+1,'/',len(files),p.name,flush=True)
    csvout(OUT/'逐图指标.csv',rows)
    # 按数据集和方法汇总指标的均值与标准差。
    summary=[]
    for split in ['开发集','测试集']:
        for method in ['原图','Gamma','全局HE','CLAHE','MSR_Retinex']:
            subset=[r for r in rows if r['split']==split and r['method']==method]
            rec={'split':split,'method':method,'n':len(subset)}
            for key in ['psnr_db','ssim_rgb','gray_mean','entropy_bits','bright_fraction_ge250','dark_fraction_le5']:
                vals=np.array([x[key] for x in subset]);rec[key+'_mean']=round(float(vals.mean()),5);rec[key+'_std']=round(float(vals.std()),5)
            summary.append(rec)
    csvout(OUT/'各方法汇总.csv',summary)
    # 十、可视化：为部分样例保存原图、各方法结果和参考图的对照图。
    fontpath='msyh.ttc'
    try:
        font=ImageFont.truetype(fontpath,19)
    except OSError:
        font=ImageFont.load_default()
    for split,files in [('开发集',dev),('测试集',test)]:
        sample=files[:4]; canvas=Image.new('RGB',(3*320,4*245),'white'); d=ImageDraw.Draw(canvas)
        for i,(p,ref) in enumerate(sample):
            names=['原图','Gamma','全局HE','CLAHE','MSR_Retinex','参考图']
            tile=Image.new('RGB',(960,245),'white');td=ImageDraw.Draw(tile)
            # Each selected image has its own 2x3 panel file.
            panel=Image.new('RGB',(960,500),'white');pd=ImageDraw.Draw(panel)
            for j,name in enumerate(names):
                f=ref if name=='参考图' else OUT/split/name/p.name
                im=Image.open(f).convert('RGB');im.thumbnail((310,208));xx=(j%3)*320; yy=(j//3)*250
                panel.paste(im,(xx,yy+30));pd.text((xx+4,yy+4),name+'  '+p.name,font=font,fill='black')
            dst=OUT/'可视化对比'/split;dst.mkdir(parents=True,exist_ok=True);panel.save(dst/(p.stem+'_对比.png'))
    # 绘制一张开发样例的灰度直方图，不使用测试图选择参数。
    p=dev[0][0];plt.figure(figsize=(9,5))
    for method in ['原图','Gamma','全局HE','CLAHE','MSR_Retinex']:
        a=load(OUT/'开发集'/method/p.name);gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);hist=np.bincount(gray.ravel(),minlength=256)/gray.size
        plt.plot(hist,label=method if method not in ['原图','全局HE'] else {'原图':'Input','全局HE':'Global HE'}[method],linewidth=1)
    plt.xlabel('Grayscale intensity');plt.ylabel('Fraction of pixels');plt.legend();plt.tight_layout();plt.savefig(OUT/'开发样例直方图.png',dpi=180);plt.close()
    print('OUTPUT',OUT,flush=True)

if __name__=='__main__':main()
