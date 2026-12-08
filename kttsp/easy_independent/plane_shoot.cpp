#include "lambert_interface.hpp"
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
using Vec = kep_toolbox::array3D;
constexpr double mu = 4.9048695e12, day = 86400.;
constexpr double pi = 3.14159265358979323846, two_pi = 2*pi;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr int max_revolutions = 20;

Vec operator+(const Vec& a,const Vec& b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
Vec operator-(const Vec& a,const Vec& b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
Vec operator*(double s,const Vec& a) { return {s*a[0],s*a[1],s*a[2]}; }
double dot(const Vec& a,const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double norm(const Vec& a) { return std::sqrt(dot(a,a)); }
Vec unit(const Vec& a) { return (1/norm(a))*a; }
Vec cross(const Vec& x,const Vec& y) {
    return {x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};
}
double phase(double angle) {
    angle = std::fmod(angle,two_pi);
    return angle>=0 ? angle : angle+two_pi;
}

struct Endpoint {
    Vec direction, position, velocity;
    double radius, epoch;
};

struct Orbit {
    double e,m,period,p,speed;
    Vec peri,quadrature,normal;

    explicit Orbit(std::array<double,6> row) {
        const auto [axis,ecc,i,node,arg,mean] = row;
        e = ecc;
        m = mean;
        period = two_pi*std::sqrt(axis*axis*axis/mu)/day;
        p = axis*(1-e*e);
        speed = std::sqrt(mu/p);
        const Vec line{std::cos(node),std::sin(node),0};
        const Vec up{-std::sin(node)*std::cos(i),std::cos(node)*std::cos(i),std::sin(i)};
        peri = std::cos(arg)*line+std::sin(arg)*up;
        quadrature = -std::sin(arg)*line+std::cos(arg)*up;
        normal = cross(peri,quadrature);
    }

    Endpoint endpoint(const Vec& u) const {
        const double c = dot(u,peri), s = dot(u,quadrature);
        const double E = std::atan2(std::sqrt(1-e*e)*s,e+c);
        const double radius = p/(1+e*c);
        return {u,radius*u,speed*((-s)*peri+(e+c)*quadrature),radius,
                phase(E-e*std::sin(E)-m)*period/two_pi};
    }
};

struct Event { double a,b,d,t,v; };
struct Range { double low,high; };
struct Job { int a,b,steps; double cap,begin,end,shortest,longest,margin; bool possible_normal; int chart; };
using Profiles = std::array<std::vector<Range>,2*49*49>;

const std::vector<Range>& measured(const Profiles& table,int a,int b,bool extra) {
    return table[(int(extra)*49+a)*49+b];
}

double existing(const std::vector<Range>& row,double departure) {
    auto entry=std::lower_bound(row.begin(),row.end(),departure,
        [](const Range& item,double ready){return item.low<ready;});
    return entry==row.end()?infinity:entry->high;
}

double cost(const Endpoint& a,const Endpoint& b,double flight,int cw) {
    try {
        kep_toolbox::lambert_problem solver(a.position,b.position,flight*day,mu,cw,max_revolutions);
        const auto& first = solver.get_v1();
        const auto& second = solver.get_v2();
        double best = infinity;
        for (size_t i=0;i<first.size();++i) {
            best = std::min(best,norm(first[i]-a.velocity)+norm(second[i]-b.velocity));
        }
        return best;
    } catch (const std::exception&) {
        return infinity;
    }
}

void roots(std::vector<double>& points,double a,double b,double c,double lo,double hi) {
    auto add = [&](double value) { if (value>lo && value<hi) points.push_back(value); };
    if (std::abs(a)<1e-16) {
        if (b) add(-c/b);
        return;
    }
    const double disc=b*b-4*a*c;
    if (disc<0) return;
    const double q=-.5*(b+std::copysign(std::sqrt(disc),b));
    add(q/a);
    if (q) add(c/q);
}

struct Conics {
    const Endpoint& a;
    const Endpoint& b;
    double cos_angle,sin_angle,ratio,radial_a,radial_b,tangent_a,tangent_b,normal_a,normal_b;
    double aa,ab,ba,bb;

    Conics(const Endpoint& first,const Endpoint& second,const Vec& h) : a(first),b(second) {
        cos_angle=std::clamp(dot(a.direction,b.direction),-1.,1.);
        sin_angle=dot(h,cross(a.direction,b.direction));
        ratio=a.radius/b.radius;
        radial_a=dot(a.velocity,a.direction);
        radial_b=dot(b.velocity,b.direction);
        tangent_a=dot(a.velocity,cross(h,a.direction));
        tangent_b=dot(b.velocity,cross(h,b.direction));
        normal_a=dot(a.velocity,h);
        normal_b=dot(b.velocity,h);
        aa=(cos_angle-ratio)/sin_angle;
        ab=(mu/a.radius)*(1-cos_angle)/sin_angle;
        ba=(1-cos_angle*ratio)/sin_angle;
        bb=-ab;
    }

    double dv(double u) const {
        const double x=aa*u+ab/u-radial_a, y=u-tangent_a;
        const double z=ba*u+bb/u-radial_b, w=ratio*u-tangent_b;
        return std::sqrt(x*x+y*y+normal_a*normal_a)+std::sqrt(z*z+w*w+normal_b*normal_b);
    }

    std::vector<Range> momentum(double cap) const {
        if (std::abs(sin_angle)<5e-10 || std::abs(normal_a)+std::abs(normal_b)>cap) return {};
        const double ca=std::sqrt(std::max(0.,cap*cap-normal_a*normal_a));
        const double cb=std::sqrt(std::max(0.,cap*cap-normal_b*normal_b));
        const double lo=std::max({1e-5,tangent_a-ca,(tangent_b-cb)/ratio});
        const double hi=std::min(tangent_a+ca,(tangent_b+cb)/ratio);
        if (lo>=hi) return {};
        std::vector<double> points{lo,hi};
        for (double sign : {-1.,1.}) {
            roots(points,aa,-(radial_a+sign*ca),ab,lo,hi);
            roots(points,ba,-(radial_b+sign*cb),bb,lo,hi);
        }
        std::sort(points.begin(),points.end());
        std::vector<Range> found;
        auto bisect = [&](double outside,double inside) {
            for (int i=0;i<25;++i) {
                double mid=.5*(outside+inside);
                if (dv(mid)<=cap) inside=mid;
                else outside=mid;
            }
            return inside;
        };
        for (size_t i=1;i<points.size();++i) {
            const double l=points[i-1],r=points[i];
            if (r-l<1e-12) continue;
            const double mid=.5*(l+r);
            if (std::abs(aa*mid+ab/mid-radial_a)>ca || std::abs(ba*mid+bb/mid-radial_b)>cb) continue;
            // Multiple subintervals avoid assuming a single global impulse minimum.
            for (int piece=0;piece<3;++piece) {
                const double left=l+(r-l)*piece/3, right=l+(r-l)*(piece+1)/3;
                double x=left,y=right;
                for (int step=0;step<24;++step) {
                    double s=x+(y-x)/3, t=y-(y-x)/3;
                    if (dv(s)<dv(t)) y=t;
                    else x=s;
                }
                const double center=.5*(x+y);
                if (dv(center)>cap) continue;
                Range band{dv(left)<=cap?left:bisect(left,center),dv(right)<=cap?right:bisect(right,center)};
                if (!found.empty() && band.low<=found.back().high+1e-10) found.back().high=band.high;
                else found.push_back(band);
            }
        }
        return found;
    }

    std::array<double,2> time(double u) const {
        const double H=u*a.radius;
        const double p=H*H/mu;
        const double c1=p/a.radius-1, c2=p/b.radius-1;
        const double s1=(c1*cos_angle-c2)/sin_angle, s2=(c1-c2*cos_angle)/sin_angle;
        const double e2=c1*c1+s1*s1, e=std::sqrt(e2);
        if (e2<1.-1e-12) {
            const double one=1-e2;
            const double a_transfer=p/one;
            const double scale=std::sqrt(a_transfer*a_transfer*a_transfer/mu)/day;
            if (e<1e-10) return {phase(std::atan2(sin_angle,cos_angle))*scale,two_pi*scale};
            const double E1=std::atan2(std::sqrt(one)*s1,e2+c1), E2=std::atan2(std::sqrt(one)*s2,e2+c2);
            return {scale*phase(E2-e*std::sin(E2)-E1+e*std::sin(E1)),two_pi*scale};
        }
        if (e2>1.+1e-12) {
            const double scale=std::sqrt(p*p*p/mu)/std::pow(e2-1,1.5)/day;
            const double sh1=std::sqrt(e2-1)*s1/(e*(1+c1)), sh2=std::sqrt(e2-1)*s2/(e*(1+c2));
            return {scale*(e*(sh2-sh1)-std::asinh(sh2)+std::asinh(sh1)),0.};
        }
        const double D1=s1/(1+c1),D2=s2/(1+c2);
        return {.5*std::sqrt(p*p*p/mu)*(D2+D2*D2*D2/3-D1-D1*D1*D1/3)/day,0.};
    }

    std::vector<Range> flight_times(double cap,double shortest,double longest) const {
        std::vector<Range> all;
        for (auto band : momentum(cap)) {
            std::array<Range,max_revolutions+1> times;
            for (auto& t:times) t={infinity,-infinity};
            for (int sample=0;sample<=12;++sample) {
                const auto [base,period]=time(band.low+(band.high-band.low)*sample/12);
                if (!std::isfinite(base) || base<=0) continue;
                int limit=period>0?max_revolutions:0;
                for (int rev=0;rev<=limit;++rev) {
                    const double t=base+rev*period;
                    times[rev].low=std::min(times[rev].low,t);
                    times[rev].high=std::max(times[rev].high,t);
                }
            }
            for (auto t:times) {
                t.low=std::max(shortest,t.low-.008);
                t.high=std::min(longest,t.high+.008);
                if (t.low<=t.high) all.push_back(t);
            }
        }
        std::sort(all.begin(),all.end(),[](auto a,auto b){return a.low<b.low;});
        std::vector<Range> result;
        for (auto t:all) {
            if (!result.empty() && result.back().high>=t.low) result.back().high=std::max(result.back().high,t.high);
            else result.push_back(t);
        }
        return result;
    }
};

std::vector<Orbit> read_orbits(const std::string& path) {
    std::ifstream file(path);
    std::vector<Orbit> result;
    std::string line;
    while (std::getline(file,line)) {
        std::istringstream row(line);
        std::array<double,6> elements;
        if (row >> elements[0] >> elements[1] >> elements[2] >> elements[3] >> elements[4] >> elements[5]) {
            result.emplace_back(elements);
        }
    }
    return result;
}

void pareto(std::vector<Event>& events,double cap) {
    std::sort(events.begin(),events.end(),[](const Event& a,const Event& b) {
        if (a.d!=b.d) return a.d>b.d;
        return a.d+a.t<b.d+b.t;
    });
    const std::array<double,4> levels = cap<200 ? std::array<double,4>{100.0001,100.6,101.5,104.}
                                               : std::array<double,4>{100.0001,600.0001,602.,605.};
    std::array<double,4> best{infinity,infinity,infinity,infinity};
    size_t keep=0;
    for (auto e:events) {
        bool useful=false;
        for (size_t i=0;i<levels.size();++i) {
            if (e.v<=levels[i] && e.d+e.t<best[i]) { best[i]=e.d+e.t; useful=true; }
        }
        if (useful) events[keep++]=e;
    }
    events.resize(keep);
}

void scan(const Orbit& x,const Orbit& y,const Job& job,const Profiles& bank,
          std::vector<Event>& out,size_t& phases,size_t& tested) {
    const Vec z=x.normal;
    const Vec ey=unit(cross(z,y.normal));
    const Vec ex=cross(ey,z);
    const double cap=job.cap+job.margin;
    const auto nominal=std::array<double,4>{100.0001,100.6,101.5,104.};
    const auto mixed=std::array<double,4>{100.0001,600.0001,602.,605.};
    const auto exceptional=std::array<double,4>{600.0001,602.,605.,605.};
    auto amplitude=[&](const Orbit& o){
        const double min_speed=o.speed*(1-o.e);
        return cap>=min_speed?pi:std::asin(cap/min_speed);
    };
    const double az=amplitude(x), ay=amplitude(y), el=std::min({pi/2,az,ay});
    std::vector<double> elevations;
    for (int j=-job.steps/2;j<=job.steps/2;++j) {
        double eta=el*j/std::max(1,job.steps/2);
        if (j) elevations.push_back(eta);
    }
    for (double small : {.000003,.00002,.00012,.0006,.0025,.008,.019,.045}) {
        if (small<el) { elevations.push_back(small); elevations.push_back(-small); }
    }
    const double cos_y=std::cos(ay),cos_z=std::cos(az);
    auto candidate_plane = [&](const Vec& h) {
            if (ay<pi && dot(y.normal,h)<cos_y) return;
            if (az<pi && dot(z,h)<cos_z) return;
            const Vec line_a=unit(cross(x.normal,h)),line_b=unit(cross(y.normal,h));
            for (double sign_a:{1.,-1.}) for (double sign_b:{1.,-1.}) {
                const auto a=x.endpoint(sign_a*line_a), b=y.endpoint(sign_b*line_b);
                ++phases;
                const Conics c(a,b,h);
                const double plane_cost=std::abs(c.normal_a)+std::abs(c.normal_b);
                if (plane_cost>cap) continue;
                const auto flights=c.flight_times(cap,job.shortest,job.longest);
                if (flights.empty()) continue;
                const auto& levels=job.cap==100?nominal:(job.possible_normal&&plane_cost<=100.?mixed:exceptional);
                const int cw=h[2]<0?1:0;
                const int begin=int(std::ceil((job.begin-a.epoch)/x.period));
                const int end=int(std::floor((job.end-a.epoch-job.shortest)/x.period));
                std::array<double,4> best{infinity,infinity,infinity,infinity};
                for (int i=end;i>=begin;--i) {
                    const double depart=a.epoch+i*x.period;
                    auto limits=best;
                    for (size_t m=0;m<levels.size();++m) {
                        limits[m]=std::min(limits[m],existing(measured(bank,job.a,job.b,levels[m]>=600),depart));
                    }
                    for (auto time:flights) {
                        if (depart+time.low>=limits[0]) break;
                        const int first=int(std::ceil((depart+time.low-b.epoch)/y.period));
                        const int last=int(std::floor((std::min(job.end,depart+time.high)-b.epoch)/y.period));
                        for (int k=first;k<=last;++k) {
                            const double arrival=b.epoch+k*y.period;
                            if (arrival>=limits[0]) break;
                            const double flight=arrival-depart;
                            if (depart<0 || flight<.001) continue;
                            ++tested;
                            const double dv=cost(a,b,flight,cw);
                            bool useful=false;
                            for (size_t m=0;m<levels.size();++m) {
                                if (dv<=levels[m] && arrival<limits[m]) {
                                    best[m]=arrival;
                                    limits[m]=arrival;
                                    useful=true;
                                }
                            }
                            if (useful && dv<=cap) out.push_back({double(job.a),double(job.b),depart,flight,dv});
                        }
                    }
                }
            }
    };
    if (job.chart!=1) {
        for (int j=0;j<=job.steps;++j) {
            const double theta=az*(2.*j/job.steps-1)+1e-8;
            const Vec equator=std::cos(theta)*z+std::sin(theta)*ex;
            for (double eta:elevations) candidate_plane(std::cos(eta)*equator+std::sin(eta)*ey);
        }
    }
    if (job.chart!=0) {
        for (const Vec pole : {x.normal,y.normal}) {
            const Vec east=cross(ey,pole);
            for (int ring=0;ring<26;++ring) {
                const double rho=std::min(.25,el)*std::exp2(-ring/2.0);
                for (int angle=0;angle<2*job.steps;++angle) {
                    const double psi=pi*(angle+.5*(ring&1))/job.steps;
                    candidate_plane(std::cos(rho)*pole+std::sin(rho)*(std::cos(psi)*east+std::sin(psi)*ey));
                }
            }
        }
    }
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto orbits=read_orbits(argv[1]);
    std::ifstream job_file(argv[2]);
    std::ofstream output(argv[3],std::ios::binary);
    std::vector<Job> jobs;
    Job job;
    while (job_file>>job.a>>job.b>>job.cap>>job.steps>>job.begin>>job.end>>job.shortest>>job.longest>>job.margin>>job.possible_normal>>job.chart) jobs.push_back(job);
    if (orbits.size()!=49 || jobs.empty() || !output) return 3;
    Profiles bank;
    std::ifstream profile_source(argv[4],std::ios::binary);
    for (auto& profile:bank) {
        uint32_t count=0;
        profile_source.read(reinterpret_cast<char*>(&count),sizeof(count));
        profile.resize(count);
        profile_source.read(reinterpret_cast<char*>(profile.data()),profile.size()*sizeof(Range));
    }
    if (!profile_source) return 4;
    size_t phases=0,lamberts=0,events=0,done=0;
    const double start=omp_get_wtime();
    #pragma omp parallel for schedule(dynamic,1)
    for (size_t index=0;index<jobs.size();++index) {
        const auto& item=jobs[index];
        std::vector<Event> rows;
        size_t phases_here=0,tested=0;
        scan(orbits[item.a],orbits[item.b],item,bank,rows,phases_here,tested);
        pareto(rows,item.cap);
        #pragma omp critical
        {
            output.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(Event));
            phases+=phases_here;
            lamberts+=tested;
            events+=rows.size();
            ++done;
            if (done%24==0 || done==jobs.size()) {
                std::cout<<"SHOOT "<<done<<'/'<<jobs.size()<<" orientations "<<phases<<" Lambert calls "<<lamberts
                         <<" arc rows "<<events<<" seconds "<<omp_get_wtime()-start<<std::endl;
            }
        }
    }
    return output?0:4;
}
