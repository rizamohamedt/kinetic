// A sheet in metres. X runs along the hem, Y across the fold and Z points up.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
struct V {
  double x = 0, y = 0, z = 0;
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  V operator*(double k) const { return {x * k, y * k, z * k}; }
  double norm() const { return sqrt(x * x + y * y + z * z); }
};
constexpr int W = 40, H = 28, N = W * H, hz = 180;
constexpr double step = .012, lengthY = step * (H - 1), dt = 1. / hz,
                 diam = .011;
struct Edge {
  int i, j;
  double rest, alpha, lambda = 0;
};
struct Cloth {
  array<V, N> p, old, vel;
  array<double, N> w;
  vector<Edge> edges;
  double mu;
  Cloth(double bend, double friction) : mu(friction) {
    for (int i = 0; i < N; i++)
      p[i] = {step * (i % W), step * (i / W), diam / 2};
    for (int i = 0; i < N; i++) {
      auto link = [&](int j, double compliance) {
        edges.push_back({i, j, (p[i] - p[j]).norm(), compliance / (dt * dt)});
      };
      if (i % W < W - 1)
        link(i + 1, 1e-7);
      if (i + W < N)
        link(i + W, 1e-7);
      if (i % W < W - 1 && i + W < N) {
        link(i + W + 1, 3e-6);
      }
      if (i % W > 0 && i + W < N) {
        link(i + W - 1, 3e-6);
      }
      if (i % W < W - 2)
        link(i + 2, bend);
      if (i + 2 * W < N)
        link(i + 2 * W, bend);
    }
  }
  // Resolve nonlocal vertex pairs using a uniform grid with hashed buckets.
  void contacts() {
    constexpr int size = 8192;
    array<int, size> head{};
    array<int, N> next;
    auto key = [](int x, int y, int z) {
      return (x + 101 * y + 10303 * z) & (size - 1);
    };
    for (int i = 0; i < N; i++) {
      int x = floor(p[i].x / diam), y = floor(p[i].y / diam),
          z = floor(p[i].z / diam);
      for (int a = x - 1; a <= x + 1; a++)
        for (int b = y - 1; b <= y + 1; b++)
          for (int c = z - 1; c <= z + 1; c++)
            for (int id = head[key(a, b, c)]; id; id = next[id - 1]) {
              int j = id - 1;
              if (abs(i % W - j % W) <= 1 && abs(i / W - j / W) <= 1)
                continue;
              V d = p[i] - p[j];
              double r = d.norm();
              if (r >= diam || r < 1e-10 || !(w[i] + w[j]))
                continue;
              V delta = d * ((diam - r) / (r * (w[i] + w[j])));
              p[i] = p[i] + delta * w[i];
              p[j] = p[j] - delta * w[j];
            }
      int cell = key(x, y, z);
      next[i] = head[cell];
      head[cell] = i + 1;
    }
  }
  void advance(int tick, double travel, double lift, double correction) {
    old = p;
    w.fill(1);
    for (int i = 0; i < N; i++) {
      vel[i].z -= 9.81 * dt;
      p[i] = p[i] + vel[i] * dt;
      if (i >= N - W && (i % W < 3 || i % W >= W - 3)) {
        w[i] = 0;
        p[i] = old[i];
      }
      if (i < W && (i < 4 || i >= W - 4) && tick <= 2 * hz) {
        double t = min(1., tick / (1.8 * hz));
        t = t * t * (3 - 2 * t);
        w[i] = 0;
        double u = max(0., 2 * t - 1);
        p[i] = {step * i, lengthY * travel * t + correction * u * u * (3 - 2 * u),
                diam * .5 + lift * sin(3.141592653589793 * t) + diam * t};
      }
    }
    for (auto &e : edges)
      e.lambda = 0;
    for (int iteration = 0; iteration < 22; iteration++) {
      for (size_t k = 0; k < edges.size(); k++) {
        auto &e = edges[iteration % 2 ? k : edges.size() - 1 - k];
        int i = e.i, j = e.j;
        V d = p[i] - p[j];
        double r = d.norm();
        if (r < 1e-10 || !(w[i] + w[j]))
          continue;
        double dl = (e.rest - r - e.alpha * e.lambda) / (w[i] + w[j] + e.alpha);
        e.lambda += dl;
        p[i] = p[i] + d * (dl * w[i] / r);
        p[j] = p[j] - d * (dl * w[j] / r);
      }
      if (iteration % 7 == 0)
        contacts();
      for (int i = 0; i < N; i++)
        if (w[i] && p[i].z < diam / 2) {
          V slide = p[i] - old[i];
          slide.z = 0;
          p[i] = p[i] - slide * min(1., mu * (diam / 2 - p[i].z) /
                                            (slide.norm() + 1e-12));
          p[i].z = diam / 2;
        }
    }
    for (int i = 0; i < N; i++)
      vel[i] = (p[i] - old[i]) * (.98 / dt);
  }
  void snapshot() {
    for (auto v : p)
      cout << lround(v.x * 1000) << ' ' << lround(v.y * 1000) << ' '
           << lround(v.z * 1000) << ' ';
    cout << '\n';
  }
};
int main(int argc, char **argv) {
  if (argc != 6 && argc != 7)
    return 2;
  double travel = stod(argv[1]), lift = stod(argv[2]), bend = stod(argv[3]),
         friction = stod(argv[4]);
  if (!(travel >= 0 && travel <= 1.05 && lift >= 0 && lift <= .25 && bend > 0 &&
        friction >= 0))
    return 2;
  Cloth sheet(bend, friction);
  bool log = stoi(argv[5]);
  if (log)
    sheet.snapshot();
  double peak = 0, correction = 0;
  bool feedback = argc == 7 && stoi(argv[6]) == 1;
  for (int t = 1; t <= 3 * hz; t++) {
    sheet.advance(t, travel, lift, correction);
    // At half phase, extrapolate the endpoint from both attached corners.
    if (feedback && t == 9 * hz / 10) {
      double projected = sheet.p[0].y + sheet.p[W - 1].y;
      if (abs(lengthY - projected) > .045)
        correction = .98 * lengthY - projected;
    }
    for (auto e : sheet.edges)
      if (e.rest < step * 1.01)
        peak = max(peak, (sheet.p[e.i] - sheet.p[e.j]).norm() / e.rest - 1);
    if (log && t % 9 == 0)
      sheet.snapshot();
  }
  double err = 0, maxerr = 0, speed = 0, surface = 0;
  for (int i = 0; i < N; i++) {
    if (!isfinite(sheet.p[i].norm()))
      return 1;
    speed = max(speed, sheet.vel[i].norm());
    double y = (i / W) * step;
    V target{step * (i % W), max(y, lengthY - y),
             y < lengthY / 2 ? diam * 1.5 : diam * .5};
    V diff = sheet.p[i] - target;
    surface += diff.norm() * diff.norm();
    if (i < W) {
      double d = (sheet.p[i] - V{step * i, lengthY, 1.5 * diam}).norm();
      err += d * d;
      maxerr = max(maxerr, d);
    }
  }
  cerr << setprecision(10) << sqrt(err / W) << ' ' << maxerr << ' ' << peak
       << ' ' << speed << ' ' << sqrt(surface / N) << '\n';
}
