#include <cassert>
#include <cstdint>
#include <sstream>
#include <iomanip>
#include <functional>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "Vec.hh"
#include "particle.h"
#include "fcache.h"
#include "root_finding.h"
#include "newton_solver.h"


using namespace std;
using namespace Unit;

const double particle::mp = 0.93827 * GeV;
const double particle::me = 5.10998e-4 * GeV;
particle::particle() :
  A_drift_HCS(1), A_drift_gc(1), m_corot(0),
  polarity(-1), B0(5 * nT), indexA(1), indexB(1), D0(5 * 1e22 * cm * cm / sec), rigidity0(1 * GeV / e), rk(3 * GeV / e / rigidity0),
  Bn(B0 * AU * AU / 1.35883),
  A(1), Z(1),
  r(AU), theta(90*deg + 1e-10), phi(1e-10), hcs(Wind(r, theta, phi, HCS::angle), "")
  {}

particle::particle(const map<string, docopt::value>& args) :
  A_drift_HCS(stod(args.at("--A-drift-HCS").asString())),
  A_drift_gc(stod(args.at("--A-drift-gc").asString())),
  m_corot(stod(args.at("--m").asString())),
  hcs_verbose(args.count("--hcs-verbose") && args.at("--hcs-verbose").asBool()),
  hcs_bracket_max_steps(args.count("--hcs-bracket-max-steps") ? args.at("--hcs-bracket-max-steps").asLong() : 0),
  polarity(args.at("--polarity").asLong()), B0(stod(args.at("--B0").asString()) * nT), indexA(stod(args.at("--indexA").asString())), indexB(stod(args.at("--indexB").asString())), D0(stod(args.at("--D0").asString()) * 1e22 * cm * cm / sec), rigidity0(stod(args.at("--R0").asString()) * GeV / e), rk(3 * GeV / e / rigidity0),
  Bn(B0 * AU * AU / 1.35883),
  A(args.at("--A").asLong()), Z(args.at("--Z").asLong()),
  r(AU), theta(90*deg + 1e-6), phi(1e-10), hcs(Wind(r, theta, phi, HCS::angle), args.at("--hcs-table").asString())
{
  if (args.count("--radial-cap")) {
    const auto& mode = args.at("--radial-cap").asString();
    if (mode == "first") radial_cap = RadialCap::First;
    else if (mode == "all") radial_cap = RadialCap::All;
    else if (mode != "off")
      throw invalid_argument("--radial-cap must be off, first or all");
  }
  if (args.count("--rin"))
    rin = stod(args.at("--rin").asString()) * AU;
  if (!(rin > 0 && rin < AU))
    throw invalid_argument("--rin must be between 0 and 1 AU");
  if (hcs_bracket_max_steps < 0)
    throw invalid_argument("--hcs-bracket-max-steps must be nonnegative");
  hcs.verbose = hcs_verbose;
  hcs.bracket_max_steps = static_cast<size_t>(hcs_bracket_max_steps);
}

particle::~particle() {}

double particle::Wind(double r, double theta, double phi, double angle) const{
  double value;
    if (0. <= theta && theta <= pi / 2.) {
      value = (1.475 - 0.4 * tanh(6.8 * ((theta - pi / 2) + (15 * deg + angle)))) * (3.5 / 5. - 1.5 / 5. * tanh((r - 90 * AU) / 1.2 / AU));
    } else if (pi / 2. < theta && theta <= pi) {
      value = (1.475 + 0.4 * tanh(6.8 * ((theta - pi / 2) - (15 * deg + angle)))) * (3.5 / 5. - 1.5 / 5. * tanh((r - 90 * AU) / 1.2 / AU));
    }
    return  value * 400 * (km / sec);
}

double particle::Wind() const {
  return Wind(r, theta, phi, HCS::angle);
}

double particle::Heav() {
  theta_s = hcs.Theta_S(r, phi);
  double value;
  if (theta <= theta_s)
    value = 1.;
  else if (theta_s < theta)
    value = -1.;

  return value;
}

double particle::B_r(double r, double theta, double heaviside) const {
  return Bn / r / r * heaviside * polarity;
}

double particle::B_p(double r, double theta, double heaviside) const {
  return - Bn / r * HCS::Omega * sin(theta) * heaviside * polarity / Vs;
}

double particle::Kpara0() const { // parallel diffusion coefficient at the earth
  const double r0 = fabs(rigidity) / rigidity0;
  const double m = 3;
  return D0 * V_p / c_speed * pow(r0, indexA)
    * pow((pow(r0, m) + pow(rk, m)) / (1 + pow(rk, m)), (indexB - indexA) / m);
}

double f_perp_t(double theta) {
  if (theta > pi / 2) theta = pi - theta;
  return 1.0 - 0.5 * tanh(8 * (theta - pi / 2 + 35 * deg));
}

void particle::K(double r, double theta, double heaviside, double kpara, double& B, double& krr, double& ktt, double& kpp, double& krp) const {
  double Br = B_r(r, theta, heaviside);
  double Bp = B_p(r, theta, heaviside);
  B = sqrt(Br * Br + Bp * Bp);

  kpara *= B0 / B;
  double k_perp_r = 0.02 * kpara;
  double k_perp_t = k_perp_r * f_perp_t(theta) * 2;

  double sin_psi = Bp / B,
         cos_psi = Br / B;

  krr = cos_psi * cos_psi * kpara + sin_psi * sin_psi * k_perp_r;
  kpp = cos_psi * cos_psi * k_perp_r + sin_psi * sin_psi * kpara;
  krp = sin_psi * cos_psi * (k_perp_r - kpara);

  ktt = k_perp_t;
}

void particle::K(double r, double theta, double heaviside, double kpara, double& krr, double& ktt, double& kpp, double& krp) const {
  double B;
  K(r, theta, heaviside, kpara, B, krr, ktt, kpp, krp);
}

void particle::coord_trans(double krr, double ktt, double kpp, double krp, double& dwr, double& dwt, double& dwp) const {
  double mrr = sqrt(2 * krr - 2 * krp * krp / kpp);
  double mrp = sqrt(2) * krp / sqrt(kpp);
  double mtt = sqrt(2 * ktt) / r;
  double mpp = sqrt(2 * kpp) / r / sin(theta);

  dwr = mrr * dwr + mrp * dwp;
  dwt = mtt * dwt;
  dwp = mpp * dwp;
}

void particle::step(const string& logname, int max_step) {
  const double initial_r = r;
  const double initial_theta = theta;
  const double initial_phi = phi;
  const double initial_Ek = Ek;
  if (!fix_seed) {
    random_device rd;
    seed = rd();
  }
  // Preserve both halves of the allocated 64-bit seed. Direct mt19937(seed)
  // truncates to 32 bits and would repeat streams after 2^32 particles.
  const auto seed64 = static_cast<std::uint64_t>(seed);
  std::seed_seq seed_words{static_cast<std::uint32_t>(seed64),
                           static_cast<std::uint32_t>(seed64 >> 32)};
  mt19937 gen(seed_words);
  double mean = 0.0;
  double dev = 1.0;
  std::normal_distribution<double> dist(mean, dev);

  available = false;
  negative_radius_loss = compression_loss = capped_outward = false;
  double record_T = 0.;

  // theta = 1e-3;
  const double dh = 1e-3;
  const double h = 1 + dh;
  Dt = 0;
  double drift = 0;
  double Vdr_gc = 0, Vdt_gc = 0, Vdp_gc = 0;
  double Vkrr = 0, Vkrp = 0;
  double Vdr_HCS = 0, Vdt_HCS = 0, Vdp_HCS = 0;
  double Rg = 0, Vns = 0, d_HCS = 0;
  double dr = 0, dtheta = 0, dphi = 0, dEk = 0, dwr = 0, dwt = 0, dwp = 0;
  double proposed_dr = 0;
  double dr2V_dr = 0;
  double krr = 0, ktt = 0, kpp = 0, krp = 0;
  double krr_dr = 0, ktt_dr = 0, kpp_dr = 0, krp_dr = 0;
  double krr_dt = 0, ktt_dt = 0, kpp_dt = 0, krp_dt = 0;
  int nflect = 0;
  int iter = 0;
  double Vdr_gc_avg = 0;
  int n_Vdr_gc = 0;

  double rmax = r;
  double outward_bound = 2 * rmax;
  bool force_outward = false;

  unique_ptr<ofstream> logfile;
  if (!logname.empty()) {
    const filesystem::path requested(logname);
    const string filename = "s" + to_string(seed) + "_" + requested.filename().string();
    const filesystem::path output = requested.parent_path() / filename;
    logfile = make_unique<ofstream>(output);
    if (!*logfile)
      throw runtime_error("could not open particle log: " + output.string());
  }

  const bool log_cap = logfile && radial_cap != RadialCap::Off;
  if (logfile) {
    *logfile << "t[month],nflect,force_outward,rmax[AU],r[AU],theta[rad],phi[rad],Ek[GeV],dEk[GeV],Vs[km/s],heav,drift[km/s],Vdr_gc[km/s],Vdt_gc[km/s],Vdp_gc[km/s],Vdr_HCS[km/s],Vdt_HCS[km/s],Vdp_HCS[km/s],d_HCS[AU],Rg[AU],dwr[AU],dwt[rad],dwp[rad],dr[AU],dtheta[rad],dphi[rad]";
    if (log_cap)
      *logfile << ",dt[s],proposed_dr[AU],c_dt[AU],capped" << setprecision(17);
    *logfile << endl;
  }
  auto write_log = [&](bool final_state = false) {
    if (logfile) {
      *logfile << Dt/day/30.
        << "," << nflect << "," << force_outward << "," << rmax/AU
        << "," << r/AU << "," << theta << "," << phi << "," << Ek/GeV << "," << dEk/GeV
        << "," << Vs / (km/sec)
        << "," << heaviside << "," << drift/(km/sec)
        << "," << Vdr_gc/(km/sec) << "," << Vdt_gc/(km/sec) << "," << Vdp_gc/(km/sec)
        << "," << Vdr_HCS/(km/sec) << "," << Vdt_HCS/(km/sec) << "," << Vdp_HCS/(km/sec)
        << "," << d_HCS/AU << "," << Rg/AU
        << "," << dwr/AU << "," << dwt << "," << dwp
        << "," << dr/AU << "," << dtheta << "," << dphi;
      if (log_cap) {
        if (final_state) *logfile << ",,,,";
        else *logfile << "," << dt/sec << "," << proposed_dr/AU << "," << c_speed*dt/AU
                      << "," << (proposed_dr > dr);
      }
      *logfile << endl;
    }
  };

  while (r<boundary) {//theta<pi/2
    if (max_step >= 0 && iter >= max_step) break;
    ++iter;

    if (r > rmax) rmax = r;
    if (r > outward_bound) force_outward = false;

    double E = 0;
    double p2 = 0;
    if(A>0){
      E = Ek + A * mp;
      p2 = E * E - A * mp * A * mp;
    }
    else{
      E = Ek + me;
      p2 = E*E - me*me;
    }

    M_p = sqrt(p2);
    rigidity = M_p / (Z * e);
    V_p = M_p / E * c_speed;
    Vs = Wind();
    hcs.t = Dt;

    // std::cout << "Mp:  " << r << "  " << M_p/GeV << "  " << Ek/GeV << "  " << mp/GeV << std::endl;
    // getchar();

    heaviside = Heav();
    double kpara = Kpara0();

    double B = 0;
    K(r, theta, heaviside, kpara, B, krr, ktt, kpp, krp);
    K(r * h, theta, heaviside, kpara, krr_dr, ktt_dr, kpp_dr, krp_dr);
    K(r, theta * h, heaviside, kpara, krr_dt, ktt_dt, kpp_dt, krp_dt);

    double dr2krr_dr = (r * r * h * h * krr_dr - r * r * krr) / r / dh;
    double dstktt_dt = (sin(theta * h) * ktt_dt - sin(theta) * ktt) / theta / dh;
    double dkrp_dp = 0,
           dkpp_dp = 0;
    double drkrp_dr = (r * h * krp_dr - r * krp) / r / dh;

    double gamma = r * HCS::Omega * sin(theta) / Vs;

    //cout << M_p << " " << V_p << " " << r / AU << " " << B0 << " " << Bn << " " << Z << " " << e << endl;
    drift = 2 * M_p * V_p * r / (3 * Z * e * Bn) * heaviside * polarity * A_drift_gc;
    Vdr_gc = drift / pow(1 + gamma * gamma, 2.) * (- gamma ) / tan(theta);
    Vdt_gc = drift / pow(1 + gamma * gamma, 2.) *  (2 + gamma * gamma) * gamma;
    Vdp_gc = drift / pow(1 + gamma * gamma, 2.) * gamma * gamma / tan(theta);

    double kmax = fmax(fmax(fmax(krr, ktt), kpp), fabs(krp));
    dt = fmax(500 * Unit::sec, kmax / c_speed / c_speed);
    if (force_outward) {
      n_Vdr_gc++;
      Vdr_gc_avg = Vdr_gc_avg * (n_Vdr_gc - 1) / n_Vdr_gc + Vdr_gc / n_Vdr_gc;
      double v_crit = fmin(c_speed, fmax(fabs(3 * Vdr_gc_avg), 8000 * km / sec)); // using the larger value of Vdr_gc_avg and ten times of solar wind velocity as criticle propagation velocity.
      dt = fmin(kpara * B0 / B / v_crit / v_crit, dt); // In outward mode, set the propagation velocity to be average value of Vdr_gc to avoid the particle catched by the drift (drift velocity in the inner region is larger than the solar wind).
    }

    Dt += dt;

    Vns = 0.;
    Rg = fabs(rigidity / (B * c_speed));
    d_HCS = hcs.get_raw_distance(r, theta);
    if (d_HCS < 2 * Rg) {
      hcs.resolution = 0.001 * Rg;
      try {
        d_HCS = fabs(hcs.get_distance(r, theta, phi));
      } catch (const exception& error) {
        if (!hcs_verbose) throw;
        ostringstream message;
        message << setprecision(17)
                << error.what()
                << "\nparticle context: seed=" << seed
                << " A=" << A << " Z=" << Z
                << " Ek_GeV=" << initial_Ek / GeV
                << " current_Ek_GeV=" << Ek / GeV
                << " launch_r_m=" << initial_r
                << " launch_theta_rad=" << initial_theta
                << " launch_phi_rad=" << initial_phi
                << " step=" << iter
                << " time_s=" << Dt
                << " current_r_m=" << r
                << " current_theta_rad=" << theta
                << " current_phi_rad=" << phi;
        throw runtime_error(message.str());
      }
      if(d_HCS < 2*Rg)
        Vns = (0.457 - 0.412 * d_HCS / Rg + 0.0915 * d_HCS * d_HCS / Rg / Rg) * V_p * polarity * (Z > 0 ? 1 : -1) * A_drift_HCS;//

      double Vrx = r * sin(theta_s) * HCS::Omega;
      double Vtx = - tan(hcs.angle_eff()) * sin(theta_s) * cos(hcs.phi0(r, phi)) * (hcs.Vs_eq * hcs.Vs_eq + Vrx * Vrx) / hcs.Vs_eq;
      double Vpx = hcs.Vs_eq;
      double Vtot = sqrt(Vrx * Vrx + Vtx * Vtx + Vpx * Vpx);

      Vdr_HCS = Vrx / Vtot * Vns;
      Vdt_HCS = Vtx / Vtot * Vns;
      Vdp_HCS = Vpx / Vtot * Vns;
    } else
      Vdr_HCS = Vdt_HCS = Vdp_HCS = 0;

    double Vdr = Vdr_gc + Vdr_HCS;
    double Vdt = Vdt_gc + Vdt_HCS;
    double Vdp = Vdp_gc + Vdp_HCS;

    dwr = dist(gen) * sqrt(dt);
    dwt = dist(gen) * sqrt(dt);
    dwp = dist(gen) * sqrt(dt);


    coord_trans(krr, ktt, kpp, krp, dwr, dwt, dwp);

    if (force_outward && dwr < 0) {
      dwr = -dwr;
      dwt = -dwt;
      dwp = -dwp;
    }

    dr = - (Vs + Vdr
            - 1 / r / r * dr2krr_dr
            - 1 / r / sin(theta) * dkrp_dp
            ) * dt
            + dwr;

    // Cap the full outward proposal before using its endpoint in the energy update.
    // Preserve inward motion, the local timestep and the random stream.
    proposed_dr = dr;
    if ((radial_cap == RadialCap::All || (radial_cap == RadialCap::First && iter == 1))
        && dr > c_speed * dt) {
      capped_outward = true;
      dr = c_speed * dt;
    }

    dtheta = - (Vdt
                - 1 / r / sin(theta) * dstktt_dt
                ) / r * dt
                + dwt;

    dphi = - (Vdp
              - 1 / r / sin(theta) * dkpp_dp
              - 1 / r * drkrp_dr
              ) / (r * sin(theta)) * dt
              + dwp + m_corot * HCS::Omega * dt;

    // A negative radius represents the antipode. Fold its magnitude before
    // deciding whether the endpoint also needs the inner-boundary reflection.
    const double proposed_r = r + dr;
    const bool crossed_origin = proposed_r < 0.;
    double r_next = fabs(proposed_r);
    const bool reflected = r_next < rin;
    if (reflected)
      r_next = 2 * rin - r_next;

    // Use the same radial endpoint for energy and position. Keep the original
    // increment on normal steps to avoid cancellation when dr is small.
    const double radial_change = crossed_origin || reflected ? r_next - r : dr;
    if (fabs(radial_change) > 1e-12 * AU) {
      const double vs_next = Wind(r_next, theta, phi, HCS::angle);
      dr2V_dr = (r_next * r_next * vs_next - r * r * Vs) / radial_change;
    } else {
      // A crossing or reflection can return to the starting radius.
      const double r_fd = r * h;
      const double vs_fd = Wind(r_fd, theta, phi, HCS::angle);
      dr2V_dr = (r_fd * r_fd * vs_fd - r * r * Vs) / (r * dh);
    }
    const double scale = fmax(r, r_next);
    dEk = dr2V_dr / 3 / scale / scale * p2 / E * dt;

    // Bit 2 describes the raw proposal. Compression uses the physical radii.
    if (dEk < 0.) {
      if (crossed_origin) negative_radius_loss = true;
      if (fmin(r, r_next) < 95 * AU && fmax(r, r_next) > 85 * AU)
        compression_loss = true;
    }
    write_log();

    r = r_next;
    if (reflected) ++nflect;

    theta += dtheta;
    phi += dphi;
    if (crossed_origin) {
      theta = pi - theta;
      phi += pi;
    }
    Ek = fabs(Ek + dEk);

    if (theta < - pi || pi < theta)
      theta -= floor(theta / (2 * pi) + 0.5) * 2 * pi;
    if (theta < 0.) {
      theta = fabs(theta);
      phi += pi;
    }
    theta = fmin(fmax(theta, 1e-3), pi - 1e-3);

    if (phi < 0 || phi >= 2 * pi)
      phi -= floor(phi / (2 * pi)) * 2 * pi;
  }

  double E = 0;
  double p2 = 0;
  if(A>0){
    E = Ek + A * mp;
    p2 = E * E - A * mp * A * mp;
  }
  else{
    E = Ek + me;
    p2 = E*E - me*me;
  }

  M_p = sqrt(p2);
  rigidity = M_p / (Z * e);
  available = r >= boundary;

  if (logfile) { // Write the final state
    write_log(true);
    logfile->close();
  }
}
