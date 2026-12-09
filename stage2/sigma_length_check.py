"""sigma(T) estimate vs measured T*_m (Sec. 4.7): estimate of T* at each L, and the estimate's L_b at the measured
median T*_m against the simulated L. Medians from stage2/analysis/ti_report.txt (L <= 128), stage2/analysis_pt128x
(kink lines Delta_eff 1.1/1.3 at L = 128, ladder to T = 0.8) and stage2/analysis_pt256/ti_report.txt (L = 256), all with
the strict PT-mode rule (2026-12-08); fits (A, C) from Table 3. Round-2 referee check, 2026-12-07; medians updated 2026-12-08."""
import numpy as np
from scipy.optimize import brentq
def s2(T): return 1.0 if T<=0 else (1+0.5*T*np.log(np.tanh(1/T)))**2
fits={'lines':(2.26,46.9),'gauss':(1.87,7.2)}
cells=[('lines',1.1,64,1.610),('lines',1.1,128,1.291),('lines',1.1,256,1.089),
       ('lines',1.3,64,1.431),('lines',1.3,128,1.014),
       ('lines',0.5,64,2.081),('lines',0.5,128,1.974),
       ('lines',0.75,64,1.924),('lines',0.75,128,1.727),('lines',0.75,256,1.593),
       ('gauss',0.5,64,1.868),('gauss',0.5,128,1.750),('gauss',0.5,256,1.599)]
Tc=2/np.log(1+np.sqrt(2))
for fam,D,L,Tm in cells:
    A,C=fits[fam]
    lnLb=lambda T: np.log(C)+A*s2(T)/D**2
    Lb_at=np.exp(lnLb(Tm))
    g=lambda T: lnLb(T)-np.log(L)
    try: Tst=brentq(g,1e-3,Tc-1e-6)
    except ValueError: Tst=float('nan')
    print(f"{fam:5s} D={D:4.2f} L={L:3d} T*meas={Tm:.3f} T*est={Tst:.3f} dT={Tst-Tm:+.2f}  L_b(est,T*meas)={Lb_at:7.1f}  ratio L_b/L={Lb_at/L:5.2f}  log10={np.log10(Lb_at/L):+.2f}")
