"""Last free turn of a homogeneous interior. Lengths in frame units.

Integrate the radial and axial Einstein equations in proper time. Check
the opening criterion and the pressure deficit, then trace the light rays.
"""
from math import pi, sqrt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre
from scipy.optimize import brentq, minimize_scalar

a = 1/sqrt(3)
peak = 2*a**3
q_ref = sqrt(17/(8*pi))


def speed(q, floor=a):
    # Smallest inward speed before the impulse compatible with
    # a subsequent radial minimum at or above the specified radius.
    return sqrt(q/(9*(q-floor)*(q*q+q*floor+floor*floor-1)))


def evolve(q, v, square=False):
    u = 1/(3*v)
    def ode(t, z):
        r, w, L, j, deficit = z
        fraction = q**2/(r*r*L)
        loss = fraction**2 if square else 0
        acc = -.5*(1+w*w)/r+1.5*(1-loss)*r
        return w, acc, j, L*(3*(1-loss)-acc/r)-j*w/r, -3*loss*w*r*r

    def crossing(t, z):
        return z[0]-a
    crossing.terminal = True

    def minimum(t, z):
        return z[1]
    minimum.direction = 1

    y = (q, -u, 1, (1+u*u)/(2*u*q), 0)
    z = solve_ivp(ode, (0, 20), y, method="DOP853", events=(crossing, minimum),
                  rtol=2e-12, atol=1e-13, dense_output=True)
    assert z.success
    r, w, L, j, loss = z.y[:,z.t < 2]
    C0 = q*(1+u*u-q*q)
    assert np.max(abs(r*(1+w*w-r*r)-C0-loss)) < 1e-8
    if C0 >= peak or q <= a:
        assert len(z.t_events[0]) == 1
    elif not square:
        assert len(z.t_events[1]) == 1
        root = brentq(lambda x: x-x**3-C0, a, q)
        assert abs(z.y_events[1][0][0]-root) < 1e-9
        r, w, L, j, _ = z.y
        assert np.min(2*w/r+j/L) > 0
        assert abs(w[-1]/r[-1]-1)+abs(j[-1]/L[-1]-1) < 2e-9
    return z


def nodes(n, length):
    x, w = roots_legendre(n)
    return (x+1)*(length/2), w*(length/2)


def patch(z, n, duration, start=0., incoming=None):
    # Use angle at the reading, integrating both arcs when necessary.
    q0,u=z.y[:2,0]
    v=-1/(3*u)
    R=q0*(1+v*v)
    if incoming is not None:
        q=incoming
        L0=sqrt(R/q-1)/v
        x,w=nodes(n,q-q0)
        past=q0+x
        t, wt=nodes(n,duration)
        r, _, L, _, _=z.sol(t)
        r=np.r_[past,r]
        L=np.r_[np.sqrt(R/past-1)/v,L]
        wt=np.r_[w/np.sqrt(R/past-1),wt]
    else:
        t, wt=nodes(n,duration-start)
        r, _, L, _, _=z.sol(t+start)
        q, _, L0, _, _=z.sol(start)
    A, B=(L0/L)**2, (q/r)**2
    def rays(alpha):
        c, s = np.cos(alpha), np.sin(alpha)
        inv = (np.outer(c*c,A)+np.outer(s*s,B))**(-.5)
        x = c*(inv@(wt*A))
        polar = s*(inv@(wt*B))/q
        arc = inv**3@(wt*A*B)
        return x, polar, arc
    end = pi/2
    if rays(end)[1][0] > pi:
        end = brentq(lambda t: rays(t)[1][0]-pi, 0, end)
    angle, weight = nodes(n,end)
    x, polar, arc = rays(angle)
    area = 4*pi*q*weight*arc*np.sin(polar)
    return 3*np.average(x*np.cos(angle), weights=area), area.sum()


def limiting_turn(n, duration):
    # Recompute the incident speed each time the trial radius changes.
    R = 5.55
    def trial(q):
        return evolve(q, sqrt(R/q-1))

    def error(q):
        return patch(trial(q), n, duration)[0] - 1

    q = brentq(error, .84, .90)
    z = trial(q)
    assert abs(q-.8683743)<1e-6 and abs(sqrt(R/q-1)-2.322)<.0005
    assert abs(z.y_events[1][0][0]-.853757)<1e-6
    assert abs((error(q+.0001)-error(q-.0001))/.0002-.254)<.0005
    assert abs(error(q_ref)+.009)<.0005
    assert abs(patch(z,n,duration)[1]-16.45)<.005
    vals = [patch(z,n,duration, incoming=1.1)[0]]
    vals += [patch(z,n,duration, start=t)[0] for t in (.2,1.,3.)]
    np.testing.assert_allclose(vals, [1.141,1.150,1.104,1.003],rtol=0,atol=.0005)
    for qi in np.linspace(q+.0001,.75*R,32):
        assert patch(z,n,duration, incoming=qi)[0] > 1
    for t in np.geomspace(.0001,3.,32):
        assert patch(z,n,duration, start=t)[0] > 1
    print("Fixed incident arc, limiting radius and sampled patch ratios",q,*vals)
    return q


def run():
    assert abs(limiting_turn(92,16)-limiting_turn(176,20)) < 1e-6
    x = brentq(lambda t: t**3-4*t+2,1.5,1.7)
    qc = x*a
    s0 = 4*qc/3
    # Independent minimization at fixed speed using the unsquared kick.
    def lower(v):
        root = brentq(lambda q: q*(1+1/(9*v*v)-q*q)-peak, a, 2)
        return root*(1+v*v)
    m = minimize_scalar(lower,bounds=(a,5),method="bounded",options={"xatol":1e-10})
    assert abs(m.fun-s0) < 2e-7 and abs(s0-1.2895163454) < 1e-10
    assert abs(qc-.9671372590) < 1e-10
    assert abs(speed(q_ref)-.87717457) < 1e-8
    assert abs(q_ref*(1+speed(q_ref)**2)-1.45525534) < 1e-8
    assert abs(speed(q_ref,.79)-1.72175294) < 1e-8
    print("Limiting turn, arc radius and speed at the estimated crossover",qc,s0,speed(q_ref))
    for q in (.68,q_ref,.95):
        for factor in (.98,.9999,1.0001,1.02):
            evolve(q,factor*speed(q))
    for q in (qc,1,1.5,3):
        evolve(q,1.1*a)
    assert 3*q_ref**2 > 1+1/(9*.8**2)
    assert evolve(q_ref,.8).t_events[0].size
    for v in (1,2):
        z = evolve(q_ref,v,True)
        assert (z.t_events[1].size==1)==(v==2)
        if v==1:
            assert z.y[-1,-1] > peak-q_ref*(1+1/9-q_ref**2)
        assert min(z.y[2]*(z.y[0]/q_ref)**2) >= 1-1e-9
    for v, expected in ((2,1.0848),(2.5,.9700)):
        z = evolve(q_ref,v)
        near = patch(z,90,16)
        far = patch(z,180,20)
        assert np.allclose(near,far,rtol=5e-6)
        assert abs(far[0]-expected)<.0006
        if v==2:
            assert abs(z.y_events[1][0][0]-.79893143) < 1e-8
        print("Speed, minimum radius, 3V/A, area at the turn", v,z.y_events[1][0][0],*far)


if __name__ == "__main__":
    run()
