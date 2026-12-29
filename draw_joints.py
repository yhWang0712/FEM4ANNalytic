"""Generate Chinese partition diagrams from the new assembly's actual port nodes."""
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle
import meshio
import numpy as np

from joints import CENTERS, OUT


INK, BLUE, GREEN = "#132f48", "#3571ab", "#00876e"
GOLD, RED = "#ffb441", "#be4238"
available = {font.name for font in font_manager.fontManager.ttflist}
fonts = [name for name in ("Heiti TC", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei")
         if name in available]
if not fonts:
    raise RuntimeError("Install Noto Sans CJK SC or another supported Chinese font")
plt.rcParams.update({"font.family": [fonts[0], "DejaVu Sans"],
                     "text.color": INK, "font.size": 12, "axes.unicode_minus": False})


def canvas(title, subtitle):
    fig = plt.figure(figsize=(14, 8), facecolor="white")
    fig.text(.045, .93, title, size=23, weight="bold")
    fig.text(.045, .875, subtitle, size=13)
    return fig


def rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white", lw=.6))


def overview():
    fig = canvas("01   |   有盖 ECU：子结构边界从 PCB 切口移到螺丝连接面",
                 "俯视 PCB，暂时隐藏上盖。绿：PCB 主体    蓝：壳体侧子结构    橙：保留的界面    尺寸单位：mm")
    for column, left in enumerate((.04, .535)):
        ax = fig.add_axes([left, .24, .425, .55])
        ax.set(xlim=(-83,83), ylim=(-83,83), aspect="equal")
        ax.axis("off")
        rect(ax,-75,-75,150,150,BLUE)
        rect(ax,-73,-73,146,146,"#d9e8f4")
        rect(ax,-65,-65,130,130,GREEN)
        for n, (x,y,_) in enumerate(CENTERS * 1000, 1):
            sx, sy = np.sign(x), np.sign(y)
            if column == 0:
                rect(ax,x-5,y-5,10,10,BLUE)
                ax.plot([65*sx,55*sx,55*sx],[55*sy,55*sy,65*sy],color=GOLD,lw=3)
            else:
                ax.add_patch(Circle((x,y),4,color=GOLD))
            ax.add_patch(Circle((x,y),1.5,color=INK))
            ax.text(48*sx,47*sy,f"S{n}",color="white",ha="center",va="center")
        ax.text(0,5,"PCB 主区" if not column else "PCB 本体（含四角）",
                color="white",ha="center",size=16)
        ax.text(0,-9,"四角各切出 10 × 10" if not column else "只在四处接触面设置端口",
                color="white",ha="center",size=11)
        ax.set_title(["原划分   /   共用切口节点","新划分   /   两侧端口独立"][column],
                     color=INK,fontsize=16,pad=3)
    fig.text(.055,.18,"原：PCB 主区  +  共享界面  +  壳体侧",size=15,weight="bold")
    fig.text(.055,.125,"壳体侧包含四块 PCB 角区、钢螺丝、柱、底壳和上盖。")
    fig.text(.055,.074,"148 个切口节点 × 3 = 444 个共用自由度。",color=BLUE)
    fig.text(.545,.18,"新：完整 PCB  +  独立连接元件  +  铝壳",size=15,weight="bold")
    fig.text(.545,.125,"铝壳含柱、底壳和上盖；钢螺丝改为等效弹簧及惯量。")
    fig.text(.545,.074,"4 处 × 2 侧 × 6 = 48 个端口自由度。",color=GREEN)
    fig.savefig(OUT/"partition.png",dpi=155)
    plt.close(fig)


def detail():
    fig = canvas("02   |   单颗螺丝：同一位置，两个独立参考点",
                 "左：穿过螺丝轴线的局部剖面，按实际尺寸绘制。右：连接拓扑，参考点仅为示意而上下分开。")
    data = meshio.read(OUT/"assembly.vtu")
    ax = fig.add_axes([.04,.23,.45,.55])
    ax.set(xlim=(-6.6,6.6),ylim=(6.7,16.2),aspect="equal")
    ax.axis("off")
    rect(ax,-5,12,3.5,1,GREEN)
    rect(ax,1.5,12,5,1,GREEN)
    rect(ax,-4,6.8,8,1.2,BLUE)
    for x in [-4,1.5]:
        rect(ax,x,8,2.5,4,BLUE)
    rect(ax,-1.5,8,3,5,"#e2e7ed")
    rect(ax,-3,13,6,2,"#e2e7ed")
    ax.text(0,14,"原螺丝轮廓",ha="center",va="center",size=11)
    ax.text(0,10.6,"钢杆",ha="center",size=10)
    ax.text(-3.75,12.42,"PCB",ha="center",color="white",size=11)
    ax.text(-2.8,9.65,"铝柱",ha="center",color="white",size=11)
    ax.text(0,7.19,"通往底壳",ha="center",color="white")
    for part, color, marker, size in [(1,BLUE,"s",60),(2,GREEN,"o",19)]:
        ids = np.unique(data.cells[0].data[data.cell_data["part"][0]==part])
        local = (data.points[ids]-CENTERS[0])*1000
        mask = (data.point_data["port"][ids]==1) & np.isclose(local[:,1],0)
        ax.scatter(local[mask,0],12+local[mask,2],s=size,marker=marker,
                   facecolor=GOLD if part==2 else "white",edgecolor=color,lw=1.1,zorder=4)
    ax.scatter(0,12,s=135,marker="D",color=RED,zorder=5)
    ax.annotate("P、H 共址：z = 12 mm",xy=(0,12),xytext=(.2,15.68),ha="center",
                arrowprops=dict(arrowstyle="->",color=RED),color=RED)
    ax.text(4.35,9.3,"蓝框 H\n柱侧",color=BLUE,ha="left")
    ax.text(3.52,13.8,"橙点 P\n板侧",color=GREEN)
    ax = fig.add_axes([.525,.23,.44,.56])
    ax.set(xlim=(0,10),ylim=(0,10))
    ax.axis("off")
    for y,color,heading,line in [(8,GREEN,"PCB 内部模态  ηP","P：136 个接触节点 → 6 个自由度"),
                                 (.15,BLUE,"壳体内部模态  ηH","H：117 个接触节点 → 6 个自由度")]:
        rect(ax,.3,y,9.4,1.85,color)
        ax.text(5,y+1.2,heading,ha="center",color="white",size=14)
        ax.text(5,y+.48,line,ha="center",color="white",size=11)
    for x, label in zip(np.linspace(1,9,6), ["kx","ky","kz","kθx","kθy","kθz"]):
        ax.plot([x,x,x-.18,x+.18,x-.18,x+.18,x,x],
                [2,3.3,3.6,3.9,4.2,4.5,4.8,8],color=RED,lw=2)
        ax.text(x,5.85,label,ha="center",color=RED,size=14,bbox=dict(fc="white",ec="none"))
    ax.text(5,7,"相对运动  Δq = qP − qH",ha="center",bbox=dict(fc="white",ec="none"))
    ax.text(5,2.72,"两侧不再共享节点，不设并联粘结",ha="center",bbox=dict(fc="white",ec="none"))
    fig.text(.05,.165,"剖面标记来自 S1 网格，节点数按整个接触面统计。重叠的橙点与蓝框是两套节点，并非粘结。",size=13)
    fig.text(.05,.11,"P：板底环面、孔壁和螺丝头下方环面。H：柱顶环面、柱孔壁和孔底。各侧接触节点由本侧参考点刚性带动。")
    fig.text(.05,.055,"灰色钢件只表示原位置：其质量与转动惯量分配到两端；弹性只由六个弹簧表示。",color=RED)
    fig.savefig(OUT/"joint_detail.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    overview()
    detail()
