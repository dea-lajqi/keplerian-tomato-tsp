from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import json, math
import numpy as np
from numba import cuda
MU = 4.9048695e12
DAY = 86400.
TICKS = 1024
MINIMUM = .0010000001
WINDOW = 0.
REVERSE_WINDOW = 0.
DEPARTURE_STEP = 19
HORIZON = 109.
MAX_FLIGHT = 12.75
ELEMENTS=[[14968611.0, 0.007282163486, 1.053864218, 0.003677831327, 3.972894704, 3.98058457], [14978277.26, 0.001158690595, 1.593610788, 0.006232981268, 2.079093608, 0.3993488927], [14974953.76, 0.001694927467, 3.037206232, 0.005568012625, 5.882033922, 4.373284192], [14980694.18, 0.002713490318, 0.02065518687, 0.003567533267, 1.765163584, 3.409860056], [3746038.9, 0.002912291402, 1.577824251, 0.001394938607, 1.835598963, 2.301919351], [15001570.63, 0.008492234105, 2.306501279, 0.006576128923, 3.570788266, 0.5885759249], [14976609.21, 0.009429097039, 0.5319321089, 0.00323202932, 3.259657612, 4.417198393], [15014249.63, 0.006334037565, 0.1143864218, 0.008714605902, 5.049620585, 1.172254253], [14953718.3, 0.002786464642, 0.8450913743, 0.00908265886, 1.505211752, 0.9104013314], [15000248.12, 0.00339029791, 1.78456917, 0.003492095746, 4.561314055, 5.636710004], [14995204.89, 0.0009717649377, 3.141592654, 0.006150072267, 6.220691804, 0.8801738263], [3749550.897, 0.001705241237, 1.543467712, 0.009488855373, 6.067245002, 5.07931034], [14974748.48, 0.005085706912, 3.16720081, 0.002492922291, 2.578511952, 4.747267813], [15001237.78, 0.001771106794, 2.724046966, 0.009404585844, 5.993710019, 5.748262495], [14997432.0, 0.00921874235, -0.02585577865, 0.001959828624, 0.2841714372, 2.044110754], [15019787.15, 0.002579416277, 1.575796327, 0.00659984046, 5.134758521, 3.488429582], [3754048.853, 0.002123391107, -0.01999152691, 0.001834045099, 1.911610391, 3.297141901], [3746521.4, 0.007851759614, 1.551926274, 0.005142344384, 3.722250515, 0.2918565507], [3743492.275, 0.0009767211401, 3.153168356, 0.004401524937, 0.7667888441, 3.111288286], [14952862.01, 0.005908929432, 1.262637061, 0.006775643618, 0.104224403, 3.21757558], [14989001.42, 0.001952429878, 2.619660545, 0.007224521153, 1.764144782, 0.152781723], [15021004.72, 0.005393422419, 0.2187728436, 0.008074401552, 5.63030769, 1.998074762], [14979212.7, 0.0001545661653, 2.828433388, 0.009283185626, 2.690360349, 6.073671356], [3738087.77, 0.009093204021, 3.126436353, 0.006625222844, 1.958538453, 3.267683749], [14978690.37, 0.009717820827, 0.6363185307, 0.009624472949, 1.581994822, 3.124304506], [15026689.6, 0.008530094555, 2.93281981, 0.002944488921, 2.41964039, 5.347849429], [14958404.15, 0.002279351625, 0.3231592654, 0.004271077886, 5.139738358, 5.408129754], [3738561.672, 0.008661761458, 0.006353243561, 0.007080725778, 0.1293361921, 6.094123332], [14974478.59, 0.00325183322, 1.585222908, 0.006375574714, 5.574522068, 2.96701388], [15024538.4, 0.001375209441, 1.471409905, 0.003410663511, 0.7129751614, 5.810021356], [14967719.66, 0.006451727904, 1.367023483, 0.00174366429, 4.341289844, 2.429929846], [15021484.34, 0.006064290597, 1.993342014, 9.197051617e-05, 0.6375645072, 4.168904567], [3744890.802, 0.009507143064, 0.01457660927, 0.005986584842, 0.9802940293, 0.9801424782], [14960873.94, 0.008021969808, -0.02673177145, 0.009868869366, 4.852156988, 1.248567451], [3748334.206, 0.001848544555, 3.171097526, 0.007751328234, 5.903045946, 5.622366061], [14950156.17, 0.005107473026, 0.4275456871, 0.004174110031, 1.395544531, 0.7531363149], [14950004.93, 0.001608080514, 2.097728436, 0.005487337894, 4.34730574, 4.096393407], [15020566.91, 0.007798755459, 1.888955592, 0.006420316462, 0.5286669918, 1.015543162], [14973670.26, 0.002848404944, 0.7407049525, 0.0003688694735, 3.830005667, 3.158425453], [14988756.22, 0.009856504541, 0.9494777961, 0.002420552715, 4.223152196, 4.785397177], [15020963.72, 0.00631138626, 2.515274123, 0.007948113035, 3.158161998, 3.624794012], [14991418.63, 0.004275410184, 3.111773858, 0.00107891427, 0.1974753977, 3.998684545], [14967903.85, 0.0007697990983, 0.01, 0.002897514529, 1.012983223, 5.841462629], [14992461.97, 0.0009028977005, 1.15825064, 0.008353024956, 2.015520591, 1.171930364], [14979017.26, 0.002652023677, 2.410887701, 0.002439896434, 6.113605621, 2.469905848], [14950041.77, 0.008154614285, 1.583793557, 0.00729007168, 4.84603451, 0.4652362679], [14959167.54, 0.007132447872, 3.157978261, 0.005612771976, 4.844129657, 3.102609236], [14967541.54, 0.007121792213, 2.202114858, 0.002372490875, 2.044546602, 4.690343829], [14991972.05, 0.002418522909, 1.680182749, 0.0009310276781, 5.637372868, 5.657493507]]
WINDOWS=[(1, 29, 100, 49.445546875, 49.752305495545926), (1, 45, 100, 55.384075261216026, 55.64311356352888), (1, 45, 100, 58.266607917408805, 59.4179898657466), (1, 48, 100, 51.78911212788092, 52.089041198262805), (1, 48, 100, 54.233051143670274, 55.897674877289006), (1, 48, 100, 55.13869497881399, 57.80199998025869), (1, 48, 100, 58.71171145982716, 61.61066561861374), (1, 48, 100, 60.73157288392314, 62.56220853356619), (9, 37, 100, 57.71342394619532, 58.937421875), (9, 37, 100, 59.62274130690476, 63.65421875), (9, 48, 100, 55.791806402712226, 55.982441984345456), (11, 30, 600, 47.174409308648855, 47.655858216269074), (15, 28, 100, 53.412624991993766, 54.02015812832581), (15, 28, 100, 56.98899540618991, 57.839765625), (15, 48, 100, 57.11875, 57.80199998025869), (15, 48, 100, 60.711004324975896, 61.61066561861374), (17, 30, 600, 47.4600225064171, 47.655858216269074), (19, 30, 100, 48.223516642533006, 48.597266199054346), (19, 30, 100, 49.94318088628274, 50.48531754716987), (19, 30, 100, 51.8375, 52.37354412948456), (19, 30, 100, 52.97913626537787, 54.26179254103365), (19, 30, 100, 54.69846563853514, 55.214310294508216), (28, 29, 100, 49.56570175991522, 49.752305495545926), (28, 45, 100, 58.34033514098493, 59.4179898657466), (28, 48, 100, 51.9, 52.089041198262805), (28, 48, 100, 54.34022730773844, 55.897674877289006), (28, 48, 100, 55.25572923527228, 57.80199998025869), (28, 48, 100, 58.83065000877844, 61.61066561861374), (28, 48, 100, 60.85052362785803, 62.56220853356619), (29, 1, 100, 50.35643757310333, 51.124921875), (29, 1, 100, 53.20967470330014, 54.96683327352579), (29, 1, 100, 55.13418197294606, 55.8925), (29, 28, 100, 50.35643757310333, 51.001875), (29, 28, 100, 53.20967470330014, 54.851484375), (29, 28, 100, 55.13418197294606, 55.783125), (29, 45, 100, 53.20967470330014, 53.658125), (30, 29, 100, 48.19973441729888, 49.71978416877404), (30, 29, 100, 51.060395498313035, 52.895326975768306), (30, 29, 100, 52.90698998837214, 53.86044368368687), (37, 31, 100, 62.40914990667422, 63.62321525689407), (45, 1, 100, 50.48764643774496, 50.89640625), (45, 1, 100, 54.055626065389, 54.675703125), (45, 15, 100, 49.53920002647833, 50.9003125), (45, 15, 100, 50.48764643774496, 52.82232007995962), (45, 15, 100, 54.055626065389, 56.613203125), (45, 15, 100, 56.071676458986644, 57.56512050149951), (45, 28, 100, 49.53920002647833, 49.937421875), (45, 28, 100, 50.48764643774496, 51.800703125), (45, 28, 100, 54.055626065389, 55.54937783189104), (45, 28, 100, 56.071676458986644, 56.48625), (48, 1, 100, 54.268545252371744, 54.83390625), (48, 1, 100, 59.06032458940549, 60.476484375), (48, 9, 100, 57.40320840553217, 58.12870547816824), (48, 9, 100, 59.30562816408381, 60.03420837585851), (48, 9, 100, 62.171716065228885, 63.793009572664886), (48, 15, 100, 62.01372538236304, 62.25578125), (48, 15, 100, 62.95897934542166, 63.29875), (48, 28, 100, 54.268545252371744, 54.7284375), (48, 28, 100, 59.06032458940549, 60.376875)]
@cuda.jit(device=True,fastmath=False)
def _time_of_flight(x, lam, rev):
    # Izzo's Lancaster, Lagrange and near-parabolic Battin expressions.
    # Reference: github.com/esa/pykep/blob/v2.6.4/src/lambert_problem.cpp
    e = x * x - 1.0
    y = math.sqrt(1.0 + lam * lam * e)
    eta = y - lam * x
    if abs(x - 1.0) < .01:
        z = (1.0 - lam - x * eta) * .5
        term, series = 1.0, 1.0
        for k in range(64):
            term *= (3.0 + k) * z / (2.5 + k)
            series += term
            if abs(term) <= 1.e-13:
                break
        extra = rev * math.pi / abs(e)**1.5 if rev else 0.0
        return (eta * eta * eta * (4.0 / 3.0) * series + 4.0 * lam * eta) * .5 + extra
    if abs(x - 1.0) < .20:
        f = math.sqrt(abs(e))
        a = 1.0 / (2.0 * f * f * f)
        if e < 0.0:
            alpha, beta = 2.0 * math.acos(x), 2.0 * math.asin(lam * f)
            return a * (alpha - math.sin(alpha) - beta + math.sin(beta) + 2.0 * rev * math.pi)
        alpha, beta = 2.0 * math.acosh(x), 2.0 * math.asinh(lam * f)
        return a * (math.sinh(alpha) - alpha - math.sinh(beta) + beta)
    f = math.sqrt(abs(e))
    g = x * y - lam * e
    if e < 0.0:
        angle = rev * math.pi + math.acos(min(1.0, max(-1.0, g)))
    else:
        angle = math.log(f * eta + g)
    return (x - lam * y - angle / f) / e

@cuda.jit(device=True,fastmath=False)
def _derivatives(x, lam, t):
    den = 1.0 - x * x
    l2 = lam * lam
    l3 = l2 * lam
    y = math.sqrt(1.0 - l2 * den)
    y3 = y * y * y
    dt = (3.0 * t * x - 2.0 + 2.0 * l3 * x / y) / den
    ddt = (3.0 * t + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y3) / den
    dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / (y3 * y * y)) / den
    return dt, ddt, dddt

@cuda.jit(device=True,fastmath=False)
def _root(target, lam, rev, x):
    for _ in range(20):
        if not math.isfinite(x) or x <= -1.0 or (rev and x >= 1.0):
            return math.nan
        t = _time_of_flight(x, lam, rev)
        err = t - target
        if abs(err) < 5.e-13 * max(1.0, target):
            return x
        if x == 1.0:
            x += 1.e-8
            continue
        dt, ddt, dddt = _derivatives(x, lam, t)
        den = dt * (dt * dt - err * ddt) + dddt * err * err / 6.0
        if den == 0.0:
            return math.nan
        step = err * (dt * dt - err * ddt * .5) / den
        x -= step
    if x > -1.0 and (rev == 0 or x < 1.0):
        if abs(_time_of_flight(x, lam, rev) - target) < 2.e-10 * max(1.0, target):
            return x
    return math.nan

@cuda.jit(device=True,fastmath=False)
def _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    y = math.sqrt(1.0 - lam * lam * (1.0 - x * x))
    radial = lam * y - x
    correction = rho * (lam * y + x)
    transverse = gamma * sigma * (y + lam * x)
    a = gamma * (radial - correction) / r1 - u1
    b = transverse / r1 - v1
    c = -gamma * (radial + correction) / r2 - u2
    d = transverse / r2 - v2
    return math.sqrt(a*a + b*b + w1*w1) + math.sqrt(c*c + d*d + w2*w2)

@cuda.jit(device=True,fastmath=False)
def _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    t0 = math.acos(lam) + lam * math.sqrt(1.0 - lam * lam)
    t1 = (2.0 / 3.0) * (1.0 - lam**3)
    revs = int(target / math.pi)
    if 0 < revs <= limit and target < t0 + revs * math.pi:
        # Only the highest candidate count needs a minimum-time test.
        x = 0.0
        converged = False
        for _ in range(16):
            dt, ddt, dddt = _derivatives(x, lam, _time_of_flight(x, lam, revs))
            den = ddt * ddt - .5 * dt * dddt
            if den == 0.0:
                break
            step = dt * ddt / den
            x -= step
            if x <= -1.0 or x >= 1.0 or not math.isfinite(x):
                break
            if abs(step) < 1.e-13:
                converged = True
                break
        if not converged:
            return math.nan, -1
        gap = target - _time_of_flight(x, lam, revs)
        if abs(gap) < 1.e-10:
            return math.nan, -1  # Coalescing roots are ambiguous at this precision.
        if gap < 0.0:
            revs -= 1
    revs = min(revs, limit)
    if target >= t0:
        x = -(target - t0) / (target - t0 + 4.0)
    elif target <= t1:
        x = 1.0 + t1 * (t1 - target) / (.4 * (1.0 - lam**5) * target)
    else:
        x = (target / t0)**(math.log(2.0) / math.log(t1 / t0)) - 1.0
    x = _root(target, lam, 0, x)
    if not math.isfinite(x):
        return math.nan, -1
    best = _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2)
    for rev in range(1, revs + 1):
        for branch in range(2):
            ratio = ((rev + 1) * math.pi / (8.0 * target) if branch == 0 else
                     8.0 * target / (rev * math.pi))
            guess = ratio**(2.0 / 3.0)
            x = _root(target, lam, rev, (guess - 1.0) / (guess + 1.0))
            if not math.isfinite(x):
                return math.nan, -1
            best = min(best, _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2))
    return best, 2 * revs + 1

@cuda.jit(device=True,fastmath=False)
def _transfer(a, b, seconds, limit, screening_cap):
    x, y, z = a[0], a[1], a[2]
    u, v, w = b[0], b[1], b[2]
    r1, r2 = math.sqrt(x*x+y*y+z*z), math.sqrt(u*u+v*v+w*w)
    dx, dy, dz = x-u, y-v, z-w
    chord = math.sqrt(dx*dx + dy*dy + dz*dz)
    x, y, z = x/r1, y/r1, z/r1
    u, v, w = u/r2, v/r2, w/r2
    hx, hy, hz = y*w-z*v, z*u-x*w, x*v-y*u
    h = math.sqrt(hx*hx + hy*hy + hz*hz)
    if h < 1.e-10 or hz == 0.0 or chord == 0.0:
        return math.nan, -1, -1, math.nan
    orientation = 1.0 if hz > 0.0 else -1.0
    hx, hy, hz = orientation*hx/h, orientation*hy/h, orientation*hz/h
    w1 = a[3]*hx + a[4]*hy + a[5]*hz
    w2 = b[3]*hx + b[4]*hy + b[5]*hz
    floor = abs(w1) + abs(w2)
    if floor > screening_cap:
        return math.inf, 0, 0, floor
    u1 = a[3]*x + a[4]*y + a[5]*z
    u2 = b[3]*u + b[4]*v + b[5]*w
    v1 = a[3]*(hy*z-hz*y) + a[4]*(hz*x-hx*z) + a[5]*(hx*y-hy*x)
    v2 = b[3]*(hy*w-hz*v) + b[4]*(hz*u-hx*w) + b[5]*(hx*v-hy*u)
    s = .5 * (r1 + r2 + chord)
    lam = orientation * math.sqrt(max(0.0, 1.0 - chord / s))
    rho = (r1 - r2) / chord
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    gamma = math.sqrt(.5 * MU * s)
    target = seconds * math.sqrt(2.0 * MU / (s*s*s))
    pro, np_ = _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2)
    retro, nr = _sense(target, -lam, limit, gamma, rho, sigma, r1, r2, u1, -v1, w1, u2, -v2, w2)
    return (min(pro, retro) if np_ > 0 and nr > 0 else math.nan), np_, nr, floor

def states(elements, times):
    axis,ecc,inc,node,peri,m0=(elements[...,j] for j in range(6))
    mean=(m0+np.sqrt(MU/axis**3)*times*DAY)%(2*np.pi)
    anomaly=mean.copy()
    for _ in range(5):
        anomaly-=(anomaly-ecc*np.sin(anomaly)-mean)/(1-ecc*np.cos(anomaly))
    p=np.stack((np.cos(node)*np.cos(peri)-np.sin(node)*np.sin(peri)*np.cos(inc),
                np.sin(node)*np.cos(peri)+np.cos(node)*np.sin(peri)*np.cos(inc),
                np.sin(peri)*np.sin(inc)),axis=-1)
    q=np.stack((-np.cos(node)*np.sin(peri)-np.sin(node)*np.cos(peri)*np.cos(inc),
                -np.sin(node)*np.sin(peri)+np.cos(node)*np.cos(peri)*np.cos(inc),
                np.cos(peri)*np.sin(inc)),axis=-1)
    c,s=np.cos(anomaly),np.sin(anomaly)
    eta=np.sqrt(1-ecc*ecc)
    speed=np.sqrt(MU/axis)/(1-ecc*c)
    r=(axis*(c-ecc))[...,None]*p+(axis*eta*s)[...,None]*q
    v=(-speed*s)[...,None]*p+(speed*eta*c)[...,None]*q
    return np.ascontiguousarray(np.concatenate((r,v),axis=-1))


@cuda.jit(fastmath=False)
def sample(departures,arrivals,queries,lags,chosen,dvs,attempts):
    out=cuda.blockIdx.x
    lane=cuda.threadIdx.x
    selected=cuda.shared.array(1,np.int32)
    costs=cuda.shared.array(128,np.float64)
    if out>=queries.shape[0]: return
    a,b,d,cap=queries[out]
    if lane==0:
        selected[0]=2147483647
        chosen[out]=-1
        attempts[out]=0
    cuda.syncthreads()
    for lo in range(0,len(lags),128):
        slot=lo+lane
        if slot<len(lags):
            q=lags[slot]
            if d+q<arrivals.shape[1]:
                dv,_,_,_=_transfer(departures[a,d],arrivals[b,d+q],(MINIMUM+q/TICKS)*DAY,20,cap)
                costs[lane]=dv
                if dv<=cap*.99997:
                    cuda.atomic.min(selected,0,slot)
        cuda.syncthreads()
        best=selected[0]
        if best!=2147483647:
            if slot==best:
                chosen[out]=lags[best]
                dvs[out]=costs[lane]
            if lane==0: attempts[out]=min(lo+128,len(lags))
            break
        if lane==0: attempts[out]=min(lo+128,len(lags))


def jobs():
    events=set()
    for a,b,cap,begin,end in WINDOWS:
        lo,hi=int(begin*TICKS),int(end*TICKS)
        stride=19
        phase=(31*a+25*b+1)%stride
        for i in range(lo+(phase-lo)%stride,hi,stride):
            events.add((a,b,i,cap))
    return np.asarray(sorted(events),dtype=np.int32),len({(a,b,c) for a,b,c,_,_ in WINDOWS})


def worker(index,part,dep,arr,lags):
    cuda.select_device(index)
    st0,st1=cuda.to_device(dep),cuda.to_device(arr)
    glags=cuda.to_device(lags)
    out=[]
    checked=0
    started=perf_counter()
    batch=65536
    for lo in range(0,len(part),batch):
        group=part[lo:lo+batch]
        data=cuda.to_device(group)
        best=cuda.device_array(len(group),dtype=np.int32)
        dv=cuda.device_array(len(group),dtype=np.float64)
        attempts=cuda.device_array(len(group),dtype=np.int32)
        sample[len(group),128](st0,st1,data,glags,best,dv,attempts)
        cuda.synchronize()
        chosen=best.copy_to_host()
        value=dv.copy_to_host()
        valid=chosen>=0
        out.append(np.column_stack((group[valid,:2],group[valid,2]/TICKS,MINIMUM+chosen[valid]/TICKS,value[valid])))
        checked+=int(attempts.copy_to_host().sum(dtype=np.int64))
        if lo%(batch*8)==0:
            print('ATLAS',index,lo+len(group),'/',len(part),'slots',checked,'seconds',round(perf_counter()-started,1),flush=True)
    data=np.concatenate(out) if out else np.empty((0,5))
    name=cuda.get_current_device().name
    elapsed=perf_counter()-started
    np.savez_compressed(f'/kaggle/working/events-{index}.npz',events=data)
    return {'device':index,'model':name.decode() if isinstance(name,bytes) else name,
            'departure_slots':len(part),'event_rows':len(data),'duration_slots_launched':checked,'seconds':elapsed}


def main():
    parallel=min(2,len(cuda.gpus))
    if not parallel: raise RuntimeError('No GPU exposed')
    matrix=np.asarray(ELEMENTS,dtype=np.float64)
    queries,pairs=jobs()
    clock=np.arange(int(HORIZON*TICKS)+1,dtype=np.float64)/TICKS
    absolute=np.arange(0,129,dtype=np.int32)
    extended=np.arange(132,int((MAX_FLIGHT-MINIMUM)*TICKS)+1,4,dtype=np.int32)
    lags=np.concatenate((absolute,extended))
    dep=states(matrix[:,None,:],clock)
    arr=states(matrix[:,None,:],clock+MINIMUM)
    parts=np.array_split(queries,parallel)
    print('INSTANCE','directed pairs',pairs,'departure queries',len(queries),'duration grid points',len(lags),flush=True)
    started=perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures=[pool.submit(worker,index,part,dep,arr,lags) for index,part in enumerate(parts)]
        performance=[f.result() for f in futures]
    result={'pairs':pairs,'devices':performance,'wall_seconds':perf_counter()-started,
            'horizon':HORIZON,'flight_limit':MAX_FLIGHT,'departure_step':DEPARTURE_STEP/TICKS,
            'phase_window':WINDOW,'reverse_window':REVERSE_WINDOW}
    Path('/kaggle/working/atlas.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
