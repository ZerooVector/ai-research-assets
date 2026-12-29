# 任意有限网络的固定驱动下界

本目录给出一组不限制状态数、不限制跃迁速率的下界证书。原始参照是[第 18 题的静默记录与完整联合律](<https://github.com/ZerooVector/ai-research-assets/blob/251a41cfc83c1f21d4333e1aa61b3ec511c463e3/随机热力学/2026-12-27%20开放问题与几何随机化/18%20传感器静默时间与最低耗散/完整记录的最低耗散/finite/finite.tex#L48-L91>)。用到[第 17 题的沿边不等式](<https://github.com/ZerooVector/ai-research-assets/blob/20837d639c867097b713922d8a69ca50a7d882d7/随机热力学/2026-12-28%20二值更新过程的耗散自举/证明.md>)和[正反向联合矩检验](<https://github.com/ZerooVector/ai-research-assets/blob/20837d639c867097b713922d8a69ca50a7d882d7/随机热力学/2026-12-28%20二值更新过程的耗散自举/后续研究/下界证明.md>)，下面写出传感器的时钟、双符号计数和新增约束。

## 数据与重放

固定 $a=d_{\rm 原稿}=3/5$。下表为单向证书按 $10^{-12}$ 向下舍入的下界。解析对照是原稿的可见短时界加隐藏谱界 $2a\operatorname{artanh}(a)+4(g-\sqrt{g^2-a^2})$。三列都用折扣 $\lambda=12$。

|$g$|96 段|320 段|640 段|
|---:|---:|---:|---:|
|0.65|2.436405669969|2.436551541622|2.436566620204|
|0.8|1.920400073522|1.920547227445|1.920562189986|
|1|1.636748911044|1.636875352499|1.636887144207|
|1.5|1.336199140840|1.336271723393|1.336278045321|
|2.2|1.167218989975|1.167261349634|1.167265033547|
|2.4|1.138124019202|1.138163002817|1.138165096617|

另运行 `python -B audit.py` 复查六个 640 段的最强证书。[独立复算](audit.json)重新展开各单元三次多项式的系数，用有理对数区间和二阶 Taylor 下界替代 Bernstein 检验，不导入主检查器。六个下界的精确分数均与首轮一致。这个程序独立检查数值证书，不代替对物理推导的复核。

在本目录执行 `python -B check.py`，重建连续对偶函数并与 [certified.csv](certified.csv) 逐项比对。只需 Python 标准库。`bound` 是分数，`floor_12` 是下取整后乘 $10^{12}$ 的整数。`eps` 是为留出验证余量而实际从下界扣除的数。文件名含 $g$、方法、分段数、折扣。`plain` 为单向，`pair` 加入同态正反向乘积，`switch` 加入跨翻转平方矩，`joint` 同时使用。`split` 为要求更强导数约束的对照。全部候选含原始求解状态和逐轮缺陷。CLARABEL 返回的 `optimal_inaccurate` 只是候选，不参与验收。

搜索程序 [search.py](search.py) 以第 17 题已公开的程序为基础。可在单独副本重算，例如

```sh
python -B search.py 320 12 plain 2.2 --quad --focus
python -B search.py 160 12 joint 2.2 --quad --focus
python -B check.py --write
```

CPython 3.12.16、NumPy 2.5.5、SciPy 1.18.1、CVXPY 1.10.0、Clarabel 0.11.1。CPU 单线程，无随机数。`--base 2.6` 或 `--base 3.4` 对应 `split`。新增约束可能改变数值求解轨迹。以同网格的 $g=2.2$ 为例，96 段加入单个跨翻转平方矩得到 1.167218989623，未优于单向。这里不把增加了约束与实际提高了证书混为一谈。

## 1. 未知量和观测恒等式

用全状态的平稳概率 $\pi$，$M$ 只含可见速率，$T=Q-M$。令 $t=M\mathbf1,\ r=M^\dagger\mathbf1$，伴随取 $\pi$ 加权。$r$ 在此是每态的反向可见速率。$\rho=1+g-\sqrt{g^2-a^2}$ 是最慢静默衰减率。对 $\lambda>0$ 取
$$
 d=(1+2g+\lambda)/a,\qquad C=(1+\lambda)d+a,\qquad
 X=C(\lambda I-T)^{-1}\mathbf1-d\mathbf1,\qquad
 Y=C(\lambda I-T^\dagger)^{-1}\mathbf1-d\mathbf1 .
$$
这里 $d$ 是程序内部的移位。$X,Y$ 同在区间 $[-d,(d+a)/\lambda]$。由记录的矩阵词、$\pi T=-\pi M$ 和静默拉普拉斯变换 $\pi(\lambda I-T)^{-1}\mathbf1=d/C$ 得
$$
 \pi r=\pi t=1,\quad\pi(rt)=1-a^2,\quad
 \pi X=\pi Y=0,\quad\pi(rX)=\pi(tY)=a,\quad
 \pi(XY)=-1 .
$$
最后一式可直接对拉普拉斯变换求导。对隐藏生成元 $H_0=T+\operatorname{diag}(t)$ 有
$$
 H_0 X=\lambda X-d-a+(X+d)t .
$$
在反向链交换 $r,t$ 以及 $X,Y$。

跨一次翻转还可用 $\langle Y,MX\rangle_\pi=1$。这是两个静默预解式夹一次翻转的可测量，故可以在四态参照上计算。参照上的 $X=(1-t)/a,\ Y=-X,\ MX=a-X$，得到所称等式。由 $2Y_i X_j\le Y_i^2+X_j^2$ 逐条可见边求和，
$$
 \frac12\pi(r X^2+t Y^2)\ge1 .
$$
单向可在正反链各取一半，因同一条记录可逆，两者成本相同。这里绝不对一般链假设 $X=(1-t)/a$ 或 $Y=-X$。

## 2. 正性和系数

设 $\mathcal J(P,N)=(P-N)\log(P/N)$。对每条可见边按端点分别归组，用对数和不等式有
$$
 \sigma_{\rm v}\ge \tfrac12\pi\mathcal J(r,t).
$$
两个端点各计一次，所以有 $1/2$。隐藏边取平稳流 $P,N$，令 $f=\sqrt H$，其中 $A,B,H$ 为一维测试函数，$0<H<4$。取
$$
 B'=A-2p,\qquad A'\ge \frac{H'^2}{4H}+\frac{p^2}{1-H/4}.
$$
由静默谱界，每个隐藏连通块都有正向量 $v$ 满足 $Tv\le-\rho v$。以
$$
 E_{ij}=(P+N)(H_i+H_j)/2-2\sqrt{PN}f_if_j
$$
记边的二次型，逐边用 $(\sqrt{Pv_j/v_i}f_i-\sqrt{Nv_i/v_j}f_j)^2\ge0$ 并求和得
$$
 \sum E_{ij}\ge\pi[(\rho-(r+t)/2)H].
$$

对于 $X_i<X_j$，$L=X_j-X_i,\ W=P L-(P-N)(u-X_i)$。直接积分得 $\mathcal J(P,N)=\int (P-N)^2/W$，而对 $\sqrt W f$ 用柯西不等式得 $E_{ij}\le\int[W f'^2+(P-N)^2H/(4W)]$。平方配方后分部积分给出
$$
 \mathcal J(P,N)-E_{ij}\ge
 L(PA_i-NA_j)+(P-N)(B_i-B_j).
$$
坐标相同时右边为零，左边非负由 $\mathcal J(P,N)\ge4(\sqrt P-\sqrt N)^2$。求和，调用隐藏漂移式和流平衡便得
$$
 \sigma\ge\pi\!\left[\tfrac12\mathcal J(r,t)+A H_0X+B(r-t)
                       +(\rho-(r+t)/2)H\right].
$$

## 3. 连续域证书

取常数 $u,w,c,m,k,D,L,M_1$，其中 $D>0,\ M_1\ge0$。以 $\underline\rho\le\rho$ 代替谱界，写
$$
 \begin{aligned}
 U(x)&= B(x)+u+wx-H(x)/2-M_1x^2,\\
 V(x)&= A(x)(x+d)-B(x)+c-H(x)/2,\\
 K(x)&= A(x)(\lambda x-d-a)+mx+k+\underline\rho H(x).
 \end{aligned}
$$
单向检验 $\mathcal J(r,t)/2+rU(x)+tV(x)+K(x)+Drt\ge0$，其中 $L=0$。若 $M_1>0$，对正反两次检验取平均。联合检验改用
$$
 U_*=\tfrac12[U(x)+V(y)],\quad V_*=\tfrac12[V(x)+U(y)],\quad
 K_*=\tfrac12[K(x)+K(y)]+Lxy .
$$
两者对全域 $r,t\ge0$ 和全部坐标成立即给出
$$
 \boxed{\sigma\ge -k-u-aw-c-D(1-a^2)+L+M_1}.
$$
程序中预留的 `moment` 用 $K(x)-Lx^2,\ L\ge0$，对应 $\pi(X^2+Y^2)/2\ge1$。

[check.py](check.py) 把候选按 $10^{-14}$ 取整。$H$ 线性，$A'$ 线性，$p$ 分段常数。逐段提高 $A'$ 端点、按整数平方根裁剪 $p$，再从首值精确积分 $A,B$。导数约束右侧是 $H$ 的凸函数，故端点检验足够。含 `base` 时分母 $4H$ 换成 $4(H-\mathrm{base})$，更强。对宽 $\Delta$ 的区间，从线性插值扣去 $\Delta^2\max(0,\sup f'')/8$ 得到 $U,V,K$ 的逐段下界，负二次项可忽略其有利曲率。$Lxy$ 在矩形上是双线性，故只验顶点。若 $r\ge t>0$，取 $v=\sqrt{t/r}$，则只需
$$
 2U_*+2V_*v^2+4\sqrt{D K_*}\,v-2(1-v^2)\log v\ge0
$$
及交换 $U_*,V_*$ 的版本。共同零流另验 $K_*\ge0$。程序对 $-\log v$ 用二分区间中点切线、对常数项用正项级数下界，检查所得三次多项式的四个 Bernstein 系数。所有舍入都向让不等式更难满足的一侧。对偶证书用有限个有理数验证连续域，无须把未知链截断到网格上。

## 4. 把一部分可见代价留在边上

将可见代价的 $\gamma\in(0,1)$ 部分按端点求和，剩余部分保留在原可见边。记 $G,J$ 为分段线性函数，$M_2$ 为无符号限制的实数。上节用 $M_1=0$，把 $U,V$ 分别换成 $U-G,V-J$，每态的 $\mathcal J(r,t)/2$ 换成 $\gamma\mathcal J(r,t)/2$，其余不变。记 $F_{ij}=\pi_i M_{ij}$，额外验证对任意 $x,y$ 和 $f,b\ge0$，
$$
 \frac{1-\gamma}{2}\mathcal J(f,b)
 +f\left[\frac{G(x)+G(y)}2+M_2xy\right]
 +b\frac{J(x)+J(y)}2\ge0 .
$$
对全部有向可见边取 $(x,y,f,b)=(Y_i,X_j,F_{ij},F_{ji})$ 后求和。由于
$$
 \sum_{ij}F_{ij}Y_iX_j=1 ,
$$
上式中 $M_2$ 贡献常数 $M_2$，而 $G,J$ 两项恰与端点检验在正反两向平均后的负项相消。故最终下界为
$$
 -k-u-aw-c-D(1-a^2)+L-M_2.
$$
不能直接保留 $G,J$ 带来的改进而漏掉 $M_2$。$G,J$ 线性插值，$M_2xy$ 也是双线性，检查全部网格顶点对已足够。实际在端点 $K$ 加 $\epsilon$、边的两个方括号各加 $\epsilon$，下界扣 $3\epsilon$。

用 `python -B edge_check.py` 检查[逐边对照](edge_bounds.json)。例如 `python -B edge_search.py 80 12 2.2 0.995 1` 在当前目录搜索，末一位为 1 时也启用同态联合矩，0 时只对两个时间方向分别检验。初次以 $e^{\pm z}$ 直接表示正反流比，在 80 段、折扣 12 的 $(g,\gamma,\text{联合})=(2.2,0.9,1),(2.2,0.995,1),(0.8,0.9,1),(2.4,0.9,1),(0.65,0.995,0)$ 均遇到 Clarabel 求解失败。把搜索线性约束除以 $\cosh z$，限制新函数的候选范围后重算。搜索只生成候选，验证器仍覆盖全部流比。48 段对半分配的样本来自第一次版本。

同为 80 段、$g=2.2$，单向为 1.167199464923，同态联合为 1.167206288549，另取 $\gamma=0.995$ 加逐边检验得到 1.167209600352。若取 $\gamma=0.9$ 则只有 1.166794467775。改变分配并非单调收紧的层级。各份通过检验的下界可以取最大值。
