#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <iomanip>
#include <cassert>
#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>
#include <limits>
#include "loginterp.h"
#include "docopt.h"
#include "particle.h"
#include "IO.h"
#include "kinematics.h"

//此处是主文件，有选项说明
using namespace std;
using namespace Unit;

namespace {

mutex simulation_mutex;

vector<string> split(const string& str, const string& splitor)
{
  if (splitor.empty())
    throw invalid_argument("separator must not be empty");

  vector<string> result;
  string::size_type c_curr = 0;
  while (true) {
    const auto c_next = str.find(splitor, c_curr);
    result.push_back(str.substr(c_curr, c_next - c_curr));
    if (c_next == string::npos) break;
    c_curr = c_next + splitor.size();
  }

  return result;
}

vector<double> get_ekin(const string& ekin_opt, bool linear = false) {
    vector<string> eks = split(ekin_opt, ",");
    if (eks.size() != 3)
      throw invalid_argument("energy grid must use min,max,nbin");
    double ekmin = stod(eks[0]) * GeV;
    double ekmax = stod(eks[1]) * GeV;
    int n = stoi(eks[2]);

    if (n < 2 || ekmin <= 0 || ekmax <= ekmin)
      throw invalid_argument("energy grid must have n >= 2 and 0 < min < max");

    vector<double> ekin;
    for (double i = 0; i < n; i++) {
        const double fraction = i / (n - 1);
        ekin.push_back(linear ? ekmin + (ekmax - ekmin) * fraction
                              : ekmin * pow(ekmax / ekmin, fraction));
    }

    return ekin;
}

vector<double> get_ekin(const map<string, docopt::value>& args, const string& key, bool linear = false) {
  if (bool(args.at(key)))
    return get_ekin(args.at(key).asString(), linear);

  return vector<double>();
}

vector<particle> simulating(const particle& template_particle, int number, int th_num, const string& logname, bool tolerate_failures) {
  vector<particle> Particle;
  Particle.resize(number);
  vector<thread> threads;
  int ip = 0;
  exception_ptr worker_error;
  auto thread_run = [template_particle, &Particle, &logname, &ip, &worker_error, number, tolerate_failures]() mutable {
    while (true) {
      int ip_local;
      {
        std::lock_guard<std::mutex> lock(simulation_mutex);
        if (worker_error || ip >= number) break;
        ip_local = ip;
        ip++;
      }
      try {
        Particle[ip_local] = template_particle;
        if (Particle[ip_local].fix_seed)
          Particle[ip_local].seed += ip_local;

        if (ip_local % 1000 == 0)
          cerr << ">>particle " << ip_local << " seed " << Particle[ip_local].seed << ": "
            << " Ek " << template_particle.Ek / Unit::GeV
            << "GeV -> ";
        Particle[ip_local].step(logname);
        if (ip_local % 1000 == 0)
          cerr << Particle[ip_local].Ek / Unit::GeV << "GeV"
            << (Particle[ip_local].available ? " success" : " fail")
            << endl;
        if (!tolerate_failures && !Particle[ip_local].available)
          throw runtime_error("particle propagation stopped before reaching the boundary");
      } catch (...) {
        lock_guard<mutex> lock(simulation_mutex);
        if (!worker_error) worker_error = current_exception();
        break;
      }
    }
  };

  if (th_num > 1) {
    for (int ith = 0; ith < th_num; ith++)
        threads.emplace_back(thread_run);

    for (int j = 0; j < th_num; j++)
        threads[j].join();

    if (worker_error) rethrow_exception(worker_error);

    if (Particle.size() != static_cast<size_t>(number)) {
        std::cout << "Particle.size(): " << Particle.size() << std::endl;
        assert(false);
    }
  } else {
    for (int i = 0; i < number; i++) {
      Particle[i] = template_particle;
      if (Particle[i].fix_seed)
        Particle[i].seed += i;

      if (i % 1000 == 0)
        cerr << ">>particle " << i << " seed " << Particle[i].seed << ": " << " Ek " << template_particle.Ek / Unit::GeV
          << "GeV -> ";
      Particle[i].step(logname);
      if (!tolerate_failures && !Particle[i].available)
        throw runtime_error("particle propagation stopped before reaching the boundary");
      if (i % 1000 == 0)
        cerr << Particle[i].Ek / Unit::GeV << "GeV" << endl;
    }
  }
  return Particle;
}

inline vector<double> get_bound(const vector<double>& x) {
  vector<double> bound;
  const size_t n = x.size();
  bound.push_back(x[0]*sqrt(x[0]/x[1]));
  for (size_t i = 0; i < n-1; i++)
    bound.push_back(sqrt(x[i] * x[i + 1]));
  bound.push_back(x[n-1]*sqrt(x[n-1]/x[n-2]));

  return bound;
}

void validate_energy_grid(const vector<double>& energy, const string& name) {
  if (energy.size() < 2)
    throw invalid_argument(name + " energy grid must contain at least two points");
  for (size_t i = 0; i < energy.size(); i++) {
    if (!isfinite(energy[i]) || energy[i] <= 0 || (i > 0 && energy[i] <= energy[i - 1]))
      throw invalid_argument(name + " energy grid must be finite, positive, and strictly increasing");
  }
}

void validate_spectrum(const vector<double>& energy, const vector<double>& flux, const string& name) {
  validate_energy_grid(energy, name);
  if (flux.size() != energy.size())
    throw invalid_argument(name + " energy and flux arrays must have the same size");
  for (const auto value : flux)
    if (!isfinite(value) || value <= 0)
      throw invalid_argument(name + " flux must be finite and positive");
}

// counting the Green function matrix, the detail could be checked in the file modulation_matrix.pdf
vector<double> count_GreenFunction(const vector<particle>& Particle, const vector<double>& ekin) {
  assert(ekin.size() >= 2 && "At least two energy grids are required in the generation of Green Function matrix.");

  vector<double> bound = get_bound(ekin);

  vector<double> bin;
  bin.resize(ekin.size());

  for (const auto& p : Particle) {
    const size_t ibin = upper_bound(bound.begin(), bound.end(), HelPropKinematics::energy_axis(p.Ek, p.A)) - bound.begin();

    if (0 < ibin && ibin < bin.size() + 1)
      bin[ibin - 1] += 1;
  }

  double sum = 0;
  for (const auto value : bin) sum += value;
  if (sum <= 0)
    throw runtime_error("all simulated LIS energies fell outside the ELIS grid");
  for (auto& v : bin) v /= sum;

  return bin; // the returned matrix counting the probability ~ \int G(p, p') dp'
}

vector<double> get_linear_bound(const vector<double>& x) {
  if (x.size() < 2)
    throw invalid_argument("linear energy grid must contain at least two points");
  const double step = x[1] - x[0];
  if (step <= 0.0)
    throw invalid_argument("linear energy grid must be strictly increasing");
  for (size_t i = 2; i < x.size(); ++i)
    if (std::abs((x[i] - x[i - 1]) - step) > 1.0e-10 * std::max(1.0, std::abs(step)))
      throw invalid_argument("linear energy grid must have uniform spacing");

  vector<double> bound;
  bound.reserve(x.size() + 1);
  bound.push_back(x.front() - 0.5 * step);
  for (size_t i = 0; i + 1 < x.size(); ++i)
    bound.push_back(0.5 * (x[i] + x[i + 1]));
  bound.push_back(x.back() + 0.5 * step);
  return bound;
}

// Backtracking through a compressive flow can yield E_exit < E_launch.
bool valid_backtrace(const particle& p) {
  const double final_axis = HelPropKinematics::energy_axis(p.Ek, p.A);
  return p.available && isfinite(p.r) && isfinite(final_axis) && final_axis > 0.;
}

unsigned event_flags(const particle& p) {
  return (valid_backtrace(p) ? 1u : 0u) | (p.negative_radius_loss ? 2u : 0u)
       | (p.compression_loss ? 4u : 0u) | (p.capped_outward ? 8u : 0u);
}

struct LinearRow {
  vector<double> delta;
  long valid = 0;
  long failed = 0;
};

LinearRow collect_delta_row(const vector<particle>& particles, double initial_axis) {
  LinearRow row;
  for (const auto& p : particles) {
    if (!valid_backtrace(p)) {
      row.failed++;
      continue;
    }
    const double final_axis = HelPropKinematics::energy_axis(p.Ek, p.A);
    row.delta.push_back(final_axis - initial_axis);
    row.valid++;
  }
  return row;
}

vector<double> histogram_delta(const vector<double>& samples, long first_bin, double step, size_t nbin) {
  vector<double> row(nbin, 0.0);
  for (const double value : samples) {
    const long index = static_cast<long>(floor(value / step)) - first_bin;
    row.at(static_cast<size_t>(index)) += 1.0;
  }
  double sum = 0.0;
  for (const auto value : row) sum += value;
  if (sum > 0.0)
    for (auto& value : row) value /= sum;
  return row;
}

vector<double> count_linear_GreenFunction(const vector<particle>& particles,
                                          const vector<double>& ekin,
                                          long& valid_count,
                                          long& failed_count) {
  const auto bound = get_linear_bound(ekin);
  vector<double> row(ekin.size(), 0.0);
  valid_count = 0;
  failed_count = 0;
  for (const auto& p : particles) {
    if (!valid_backtrace(p)) {
      failed_count++;
      continue;
    }
    valid_count++;
    const double final_axis = HelPropKinematics::energy_axis(p.Ek, p.A);
    const size_t index = upper_bound(bound.begin(), bound.end(), final_axis) - bound.begin();
    if (index > 0 && index <= row.size()) {
      row[index - 1] += 1.0;
    }
  }
  double sum = 0.0;
  for (const auto value : row) sum += value;
  if (sum > 0.0)
    for (auto& value : row) value /= sum;
  return row;
}

static char USAGE[] = R"(
This Routine is used to simulate the modulation of particle within heliosphere.

    Usage:
      ./HelProp [options] <inspec> <outspec>
      ./HelProp [options] <outmatrix>

    Options:
      -h --help                         Show this help.
      -s SEED, --seed SEED              The global seed of this routine, it would be automatically given if not assigned.
      -n NTH, --nthread NTH             The number of threads used in this routine [default: 1].
      --number NUMBER                   The simulation particle number in each bin[default: 1000].
      --exit-audit FILE                 Also write row, seed, availability, signed shift (GeV), final r (AU).
      --row-plan FILE                   Writes signed-v2 rows with separate shift and status fields.
      -A A, --A A                       The nucleon number A; use 0 for an electron or positron [default: 1].
      -Z Z, --Z Z                       The charge number Z; use -1 for an electron and +1 for a positron when A=0 [default: 1].
      -B B0, --B0 B0                    The magnetic strength around the Earth in nT [default: 5].
      -p POLARITY, --polarity POLARITY  The direction polarity of the magnetic field [default: -1].
      -a ANGLE, --angle ANGLE           Tilt angle of HCS in deg [default: 15].
      --A-drift-HCS DHCS                The normalization of HCS drift [default: 1].
      --A-drift-gc DGC                  The normalization of gradient-curvature drift [default: 1].
      --hcs-osc-amp AMP                 HCS tilt perturbation amplitude in deg [default: 0].
      --hcs-osc-phase PHASE             HCS tilt perturbation phase in deg [default: 0].
      --hcs-omega OMEGA                 HCS tilt perturbation angular frequency in units of HCS::Omega [default: 1].
      --hcs-verbose                     Print reproducibility details if HCS spiral bracketing fails.
      --hcs-bracket-max-steps STEPS     Maximum spiral sign-bracket attempts; 0 means unlimited [default: 0].
      -D D0, --D0 D0                    Reference diffusion coefficient in unit 1e22 cm^2/s [default: 5].
      -R R0, --R0 R0                    Reference rigidity for the diffusion coefficient in unit GV [default: 1].
      --indexA INDEXA                   Diffusion index a [default: 1].
      --indexB INDEXB                   Diffusion index b [default: 1].
      --radial-cap MODE                 Limit outward dr to c*dt on step one (first), every step (all), or neither (off) [default: off].
      --rin RIN                         Inner reflecting boundary in AU [default: 0.2].
      --m M                             Co-rotation factor in azimuthal drift [default: 0].
      --etoa ETOA                       The kinetic energy per nucleon (or particle kinetic energy for A=0) of TOA spectrum in format min,max,nbin in GeV; follows the input spec if not given.
      --elis ELIS                       The kinetic energy per nucleon (or particle kinetic energy for A=0) of LIS spectrum in format min,max,nbin in GeV; follows the input spec or etoa if not given.
      --linear-bin MODE                 Linear-bin mode: 0 writes a primitive ETOA x DELTA matrix; 1 writes a direct linear ETOA x ELIS matrix.
      --sample                          If given, to store the samples to the outmatrix or not, only available for BSON format.
      --iotype IOTYPE                   The input/output type (TXT, CSV, or BSON) [default: TXT].
      --hcs-table HCS_TABLE             If the dir of the table generated by gen_HCS_distance_map given, to interpolate the HCS distance with it [default: ""].
      --append                          Append the output to existing file [default: false].
      --logname LOGNAME                 The output logfile name.
)";

} // namespace

int main(int argc, char* argv[]) {
  try {
  std::map<std::string, docopt::value> args = docopt::docopt(USAGE, {argv + 1, argv + argc}, true);

  cout << "==================== HelProp ====================" << endl;

  unique_ptr<IO> io;
  if (args.at("--iotype").asString() == "TXT")
    io = make_unique<IO_TXT>();
  else if (args.at("--iotype").asString() == "CSV")
    io = make_unique<IO_CSV>();
  else if (args.at("--iotype").asString() == "BSON")
    io = make_unique<IO_BSON>();
  else
    throw invalid_argument("--iotype must be TXT, CSV, or BSON");

  io->eunit = GeV;
  IO::WRITEMODE write_mode = args.at("--append").asBool() ? IO::APPEND : IO::RECREATE;

  io->set_params(args);

  HCS::angle = stod(args.at("--angle").asString()) * Unit::deg;
  HCS::angle_osc_amp = stod(args.at("--hcs-osc-amp").asString()) * Unit::deg;
  HCS::angle_osc_phase = stod(args.at("--hcs-osc-phase").asString()) * Unit::deg;
  HCS::hcs_omega = stod(args.at("--hcs-omega").asString()) * HCS::Omega;
  HCS::hcsform = HCS::Kota_Jokipii;

  const bool has_linear_mode = bool(args.at("--linear-bin"));
  int linear_mode = -1;
  if (has_linear_mode) {
    linear_mode = args.at("--linear-bin").asLong();
    if (linear_mode != 0 && linear_mode != 1)
      throw invalid_argument("--linear-bin must be 0 or 1");
  }
  const bool matrix_only = bool(args.at("<outmatrix>"));

  // Set spectrum energy bins.  Linear modes intentionally use an arithmetic grid.
  vector<double> EIN,
   ELIS = linear_mode == 0 ? vector<double>() : get_ekin(args, "--elis", linear_mode == 1),
   ETOA = get_ekin(args, "--etoa", has_linear_mode);
  vector<double> flux;   // boundary differential flux

  if (bool(args.at("<inspec>")) && !io->readspec(args.at("<inspec>").asString(), EIN, flux))
    throw invalid_argument("could not read input spectrum");

  if (linear_mode == 0 && bool(args.at("--elis")))
    throw invalid_argument("--elis is not accepted with --linear-bin 0");
  if (linear_mode == 1 && !bool(args.at("--elis")))
    throw invalid_argument("--linear-bin 1 requires --elis");

  if (ETOA.empty()) ETOA = EIN;
  if (ETOA.empty())
    throw invalid_argument("the TOA energy grid must be supplied by the input spectrum or --etoa");

  if (ELIS.empty() && linear_mode != 0) ELIS = EIN.empty() ? ETOA : EIN;

  validate_energy_grid(ETOA, "TOA");
  if (linear_mode != 0)
    validate_energy_grid(ELIS, "LIS");
  if (!matrix_only)
    validate_spectrum(EIN, flux, "input");

  cout << "ETOA.size() = " << ETOA.size() << endl;
  vector<vector<double>> weight;  // Green function matrix
  vector<long> valid_counts, failed_counts;
  vector<LinearRow> delta_rows;
  string output_axis = linear_mode == 0 ? "DELTA" : "ELIS";

  int number = args.at("--number").asLong();
  int th_num = args.at("--nthread").asLong();
  if (number <= 0)
    throw invalid_argument("--number must be positive");
  if (th_num <= 0)
    throw invalid_argument("--nthread must be positive");
  bool fix_seed = bool(args.at("--seed"));
  long seed = fix_seed ? args.at("--seed").asLong() : 0;
  int A = args.at("--A").asLong();
  int Z = args.at("--Z").asLong();
  if (A < 0 || Z == 0 || (A == 0 && std::abs(Z) != 1))
    throw invalid_argument("use A >= 0, nonzero Z, and A=0 with Z=-1 (electron) or Z=1 (positron)");
  particle one(args);
  if (one.radial_cap != particle::RadialCap::Off)
    io->params["radial_cap_" + args.at("--radial-cap").asString()] = 1.;

  // Keep the complete arithmetic grid even when only selected rows are launched.
  // Return events in particle order so later count/spacing tests reuse exact prefixes.
  if (args.at("--exit-audit") && !args.at("--row-plan"))
    throw invalid_argument("--exit-audit requires --row-plan");
  if (args.at("--row-plan")) {
    if (!matrix_only || linear_mode != 0 || args.at("--append").asBool() ||
        args.at("--sample").asBool() || fix_seed || sizeof(long)<8)
      throw invalid_argument("row plans require 64-bit long, --linear-bin=0 and a fresh matrix output without --seed/--sample");
    ifstream plan(args.at("--row-plan").asString());
    if (!plan) throw invalid_argument("cannot read row plan");
    struct Task { int row, count; long first; };
    vector<Task> tasks;
    string line;
    int previous = -1;
    long end = 0;
    while (getline(plan,line)) {
      if (line.empty()) continue;
      istringstream input(line);
      Task job;
      char comma1, comma2, extra;
      if (!(input >> job.row >> comma1 >> job.count >> comma2 >> job.first) ||
          comma1 != ',' || comma2 != ',' || (input >> extra) ||
          job.row <= previous || job.row >= static_cast<int>(ETOA.size()) ||
          job.count < 0 || job.first < end ||
          job.first > numeric_limits<long>::max()-job.count)
        throw invalid_argument("invalid, unsorted or overlapping row plan");
      previous = job.row;
      if (!job.count) continue;
      end = job.first + job.count;
      tasks.push_back(job);
    }
    if (tasks.empty() || plan.bad()) throw invalid_argument("empty or unreadable row plan");
    ofstream events(args.at("<outmatrix>").asString());
    events.exceptions(ios::badbit | ios::failbit);
    events << setprecision(17);
    ofstream audit;
    if (args.at("--exit-audit")) {
      audit.exceptions(ios::badbit | ios::failbit);
      audit.open(args.at("--exit-audit").asString());
      audit << setprecision(17);
    }
    for (const auto& job : tasks) {
      const double initial = ETOA[job.row];
      one.Ek = A > 0 ? initial*A : initial;
      one.fix_seed = true;
      one.seed = job.first;
      const auto start = clock();
      const auto batch = simulating(one,job.count,th_num,"",true);
      const double cpu = double(clock()-start)/CLOCKS_PER_SEC;
      events << job.row << ' ' << initial/GeV << ' ' << job.first << ' ' << job.count << ' ' << cpu << " signed-v2";
      for (const auto& event : batch) {
        double delta = (HelPropKinematics::energy_axis(event.Ek,A)-initial)/GeV;
        events << ' ' << delta << ' ' << event_flags(event);
        if (audit.is_open())
          audit << job.row << ' ' << event.seed << ' ' << event.available
                << ' ' << delta << ' ' << event.r/AU << '\n';
      }
      events << endl;
    }
    events.close();
    if (audit.is_open()) audit.close();
    return 0;
  }

  for (int i = 0; i < ETOA.size(); i++) {
    one.Ek = A > 0 ? ETOA[i] * A : ETOA[i];
    one.fix_seed = fix_seed;
    one.seed = seed + i * number;

    cout << "simulating Ek = " << one.Ek / Unit::GeV << endl;
    time_t start = clock();
    auto Particle = simulating(
      one,
      number,
      th_num,
      bool(args.at("--logname")) ? args.at("--logname").asString() : "",
      has_linear_mode);
    cout << "time costed per particle: " << (clock() - start) / (double)CLOCKS_PER_SEC * 1e3 / number << "ms" << endl;

    if (linear_mode == 0) {
      auto row = collect_delta_row(Particle, ETOA[i]);
      delta_rows.push_back(std::move(row));
    } else if (linear_mode == 1) {
      long valid = 0, failed = 0;
      auto bin = count_linear_GreenFunction(Particle, ELIS, valid, failed);
      weight.push_back(bin);
      valid_counts.push_back(valid);
      failed_counts.push_back(failed);
    } else {
      auto bin = count_GreenFunction(Particle, ELIS);
      weight.push_back(bin);
    }
    if (has_linear_mode && linear_mode != 0) {
      long failed = 0;
      for (const auto& p : Particle)
        if (!valid_backtrace(p)) failed++;
      cerr << "ETOA " << ETOA[i] / GeV << " GeV: " << failed
           << "/" << Particle.size() << " particles failed" << endl;
    }
    if (args.at("--sample").asBool())
      for (const auto& p : Particle) {
        io->seed.push_back(p.seed);
        io->etoa.push_back(one.Ek / GeV);
        io->elis.push_back(p.Ek / GeV);
        io->tcost.push_back(p.Dt / day);
    }
  }

  if (linear_mode == 0) {
    double minimum = numeric_limits<double>::infinity();
    double maximum = -numeric_limits<double>::infinity();
    for (const auto& row : delta_rows)
      for (const auto value : row.delta) {
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
      }
    if (!isfinite(minimum) || !isfinite(maximum))
      throw runtime_error("no valid particles remained for the primitive delta matrix");

    const double step = ETOA[1] - ETOA[0];
    // Include the last occupied cell even when the maximum lies on a bin edge.
    const long first_bin = static_cast<long>(floor(minimum / step));
    const long last_bin = static_cast<long>(floor(maximum / step));
    const size_t nbin = static_cast<size_t>(last_bin - first_bin + 1);
    ELIS.clear();
    ELIS.reserve(nbin);
    for (size_t i = 0; i < nbin; ++i)
      ELIS.push_back((first_bin + static_cast<double>(i) + 0.5) * step);
    for (size_t irow = 0; irow < delta_rows.size(); ++irow) {
      const auto& row = delta_rows[irow];
      weight.push_back(histogram_delta(row.delta, first_bin, step, nbin));
      valid_counts.push_back(row.valid);
      failed_counts.push_back(row.failed);
      cerr << "ETOA " << ETOA[irow] / GeV << " GeV: "
           << row.failed << "/" << (row.valid + row.failed) << " particles failed" << endl;
    }
  }

  if (bool(args.at("<outmatrix>"))) {
    if (!io->writematrix(args.at("<outmatrix>").asString(), ETOA, ELIS, weight, write_mode, output_axis, valid_counts, failed_counts))
      throw runtime_error("could not write output matrix");
    return 0;
  }

  vector<double> pLIS, pTOA;
  if (linear_mode != 0)
    for (auto E : ELIS) pLIS.push_back(HelPropKinematics::kinetic_to_momentum(E, A));
  for (auto E : ETOA) pTOA.push_back(HelPropKinematics::kinetic_to_momentum(E, A));

  LogInterp f_lis(EIN, flux);
  vector<double> FLIS;
  if (linear_mode != 0)
    for (const auto& e : ELIS)
      FLIS.push_back(f_lis(e));

  vector<double> Ospec;
  for (int itoa = 0; itoa < weight.size(); itoa++) {
    double value = 0;

    if (linear_mode == 0) {
      static bool warned = false;
      for (int idelta = 0; idelta < ELIS.size(); idelta++) {
        if (weight[itoa][idelta] == 0.) continue;
        double energy = ETOA[itoa] + ELIS[idelta];
        // A populated bin straddling zero has a positive physical sub-interval.
        const double half_step = (ETOA[1] - ETOA[0]) / 2.;
        if (energy < half_step) energy = 0.5 * (energy + half_step);
        if (!(energy > 0.)) throw runtime_error("DELTA bin has no positive exit energy");
        if ((energy < EIN.front() || energy > EIN.back()) && !warned) {
          cerr << "warning: delta folding requests LIS energies outside the input spectrum range; extrapolation is used" << endl;
          warned = true;
        }
        const double p = HelPropKinematics::kinetic_to_momentum(energy, A);
        value += weight[itoa][idelta] * f_lis(energy) / p / p * pTOA[itoa] * pTOA[itoa];
      }
    } else {
      for (int ilis = 0; ilis < ELIS.size(); ilis++)
        value += weight[itoa][ilis] * FLIS[ilis] / pLIS[ilis] / pLIS[ilis] * pTOA[itoa] * pTOA[itoa];
    }

    Ospec.push_back(value);
  }

  if (!io->writespec(args.at("<outspec>").asString(), ETOA, Ospec, write_mode))
    throw runtime_error("could not write output spectrum");

  return 0;
  } catch (const exception& error) {
    cerr << "HelProp: " << error.what() << endl;
    return 1;
  }
}
