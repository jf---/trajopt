#include <cmath>
#include <iostream>
#include <limits>
#include <piqp/piqp.hpp>

#ifndef PIQP_HAS_BLASFEO
#error "piqp::piqp does not define PIQP_HAS_BLASFEO"
#endif

namespace
{
// Agreement required between the multistage and the reference LDLT solution; both solve to PIQP's default
// eps_abs = 1e-8, so a few orders of magnitude above that
constexpr double SOLUTION_TOLERANCE = 1e-6;

piqp::Status solve(piqp::KKTSolver kkt_solver, Eigen::VectorXd& x)
{
  const int n = 2;
  const int p = 1;
  const int m = 2;

  Eigen::SparseMatrix<double> P(n, n);
  P.insert(0, 0) = 6;
  P.insert(1, 1) = 4;
  P.makeCompressed();
  Eigen::VectorXd c(n);
  c << -1, -4;

  Eigen::SparseMatrix<double> A(p, n);
  A.insert(0, 0) = 1;
  A.insert(0, 1) = -2;
  A.makeCompressed();
  Eigen::VectorXd b(p);
  b << 1;

  Eigen::SparseMatrix<double> G(m, n);
  G.insert(0, 0) = 1;
  G.insert(0, 1) = -1;
  G.insert(1, 0) = 2;
  G.makeCompressed();
  Eigen::VectorXd h_u(m);
  h_u << 0.2, -1;

  Eigen::VectorXd x_l(n);
  x_l << -1, -std::numeric_limits<double>::infinity();
  Eigen::VectorXd x_u(n);
  x_u << 1, std::numeric_limits<double>::infinity();

  piqp::SparseSolver<double> solver;
  solver.settings().kkt_solver = kkt_solver;
  solver.setup(P, c, A, b, G, piqp::nullopt, h_u, x_l, x_u);
  const piqp::Status status = solver.solve();
  x = solver.result().x;
  return status;
}
}  // namespace

int main()
{
  Eigen::VectorXd x_reference;
  const piqp::Status reference_status = solve(piqp::KKTSolver::sparse_ldlt, x_reference);
  if (reference_status != piqp::Status::PIQP_SOLVED)
  {
    std::cerr << "sparse_ldlt: " << reference_status << "\n";
    return 1;
  }

  // Without BLASFEO, setup with sparse_multistage fails and solve() does not report PIQP_SOLVED
  Eigen::VectorXd x_multistage;
  const piqp::Status multistage_status = solve(piqp::KKTSolver::sparse_multistage, x_multistage);
  if (multistage_status != piqp::Status::PIQP_SOLVED)
  {
    std::cerr << "sparse_multistage: " << multistage_status << "\n";
    return 1;
  }

  const double deviation = (x_multistage - x_reference).cwiseAbs().maxCoeff();
  if (!(deviation <= SOLUTION_TOLERANCE))
  {
    std::cerr << "sparse_multistage x = " << x_multistage.transpose() << ", sparse_ldlt x = " << x_reference.transpose()
              << "\n";
    return 1;
  }

  std::cout << "sparse_multistage x = " << x_multistage.transpose() << "\n";
  return 0;
}
