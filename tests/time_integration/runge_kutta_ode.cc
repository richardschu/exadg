/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

// Runge-Kutta schemes given by a Butcher tableau for systems of ODEs:
//  - type and order according to the coefficients, rejection of wrong tableaus
//  - order of convergence for a linear system with time-dependent right-hand
//    side and for a nonlinear system
//  - sub-steps of explicit schemes
//  - stiff system with a large time step size
//  - repetition of a time step gives an identical result

// C/C++
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/time_integration/runge_kutta_ode.h>

using namespace ExaDG;

using VectorType = ODESystem::VectorType;

// y' = -y + sin(t) and an oscillator, unknowns of different magnitude
class LinearODE : public ODESystem
{
public:
  static double constexpr magnitude = 1.e6;

  unsigned int
  size() const final
  {
    return 3;
  }

  void
  evaluate(VectorType & f, VectorType const & y, double const t) const final
  {
    f[0] = -y[0] + std::sin(t);
    f[1] = 2. * y[2] / magnitude;
    f[2] = -2. * y[1] * magnitude;
  }

  double
  get_scale(unsigned int const i) const final
  {
    return i == 2 ? magnitude : 1.0;
  }

  static VectorType
  solution(double const t)
  {
    VectorType y(3);
    y[0] = 0.5 * (std::sin(t) - std::cos(t)) + 1.5 * std::exp(-t);
    y[1] = std::cos(2. * t);
    y[2] = -std::sin(2. * t) * magnitude;
    return y;
  }

  static double
  error(VectorType const & y, double const t)
  {
    VectorType e = solution(t);
    e -= y;
    e[2] /= magnitude;
    return e.linfty_norm();
  }
};

// y' = y^2 cos(t) with the solution y = 1 / (2 - sin(t)), Jacobian given
class NonlinearODE : public ODESystem
{
public:
  unsigned int
  size() const final
  {
    return 1;
  }

  void
  evaluate(VectorType & f, VectorType const & y, double const t) const final
  {
    f[0] = y[0] * y[0] * std::cos(t);
  }

  void
  compute_jacobian(std::vector<MatrixEntry> & jacobian,
                   VectorType const &         y,
                   double const               t) const final
  {
    // entries given twice are added
    jacobian = {{0, 0, y[0] * std::cos(t)}, {0, 0, y[0] * std::cos(t)}};
  }

  static VectorType
  solution(double const t)
  {
    VectorType y(1);
    y[0] = 1. / (2. - std::sin(t));
    return y;
  }

  static double
  error(VectorType const & y, double const t)
  {
    return std::abs(y[0] - solution(t)[0]);
  }
};

// y' = -lambda (y - cos(t)) - sin(t) with the solution y = cos(t)
class StiffODE : public ODESystem
{
public:
  StiffODE(double const lambda_in) : lambda(lambda_in)
  {
  }

  unsigned int
  size() const final
  {
    return 1;
  }

  void
  evaluate(VectorType & f, VectorType const & y, double const t) const final
  {
    f[0] = -lambda * (y[0] - std::cos(t)) - std::sin(t);
  }

  double
  get_max_time_step_size(VectorType const &, double const) const final
  {
    return 2. / lambda;
  }

private:
  double const lambda;
};

template<typename ODE>
double
compute_error(ODE const & ode, ButcherTableau const & tableau, unsigned int const n_time_steps)
{
  double const end_time = 2.0;

  std::shared_ptr<RungeKuttaBase> scheme = create_runge_kutta(tableau);

  VectorType y = ODE::solution(0.0);
  for(unsigned int n = 0; n < n_time_steps; ++n)
    scheme->advance(ode, y, n * end_time / n_time_steps, (n + 1) * end_time / n_time_steps);

  return ODE::error(y, end_time);
}

template<typename ODE>
double
compute_convergence_order(ButcherTableau const & tableau, unsigned int const n_time_steps)
{
  ODE const ode;
  return std::log2(compute_error(ode, tableau, n_time_steps) /
                   compute_error(ode, tableau, 2 * n_time_steps));
}

std::string
to_string(ButcherTableauType const type)
{
  switch(type)
  {
    case ButcherTableauType::Explicit:
      return "explicit";
    case ButcherTableauType::DiagonallyImplicit:
      return "diagonally implicit";
    default:
      return "fully implicit";
  }
}

void
test_scheme(std::string const &    name,
            ButcherTableau const & tableau,
            unsigned int const     expected_order,
            unsigned int const     n_time_steps)
{
  double const linear    = compute_convergence_order<LinearODE>(tableau, n_time_steps);
  double const nonlinear = compute_convergence_order<NonlinearODE>(tableau, n_time_steps);

  auto const reached = [&](double const order) {
    return order > expected_order - 0.15 ? std::string("yes") :
                                           "no (" + std::to_string(order) + ")";
  };

  std::cout << std::left << std::setw(16) << name << to_string(tableau.get_type())
            << ", stages: " << tableau.n_stages() << ", order conditions: " << tableau.get_order()
            << ", stiffly accurate: " << (tableau.is_stiffly_accurate() ? "yes" : "no")
            << ", order " << expected_order << " reached (linear, nonlinear): " << reached(linear)
            << ", " << reached(nonlinear) << std::endl;
}

template<typename Function>
void
expect_error(std::string const & name, std::string const & message, Function const & function)
{
  bool found = false;
  try
  {
    function();
  }
  catch(dealii::ExceptionBase const & exception)
  {
    // the lines of long messages are wrapped
    std::istringstream stream(exception.what());
    std::string        text, word;
    while(stream >> word)
      text += word + " ";
    found = text.find(message) != std::string::npos;
  }
  std::cout << name << ": " << (found ? "rejected" : "NOT REJECTED") << std::endl;
}

int
main(int argc, char * argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  dealii::deal_II_exceptions::disable_abort_on_exception();

  std::cout << "Order of convergence:" << std::endl;
  test_scheme("ExplicitEuler1", ButcherTableau(RungeKuttaScheme::ExplicitEuler1), 1, 320);
  test_scheme("Heun2", ButcherTableau(RungeKuttaScheme::Heun2), 2, 40);
  test_scheme("SSPRK3", ButcherTableau(RungeKuttaScheme::SSPRK3), 3, 40);
  test_scheme("ClassicalRK4", ButcherTableau(RungeKuttaScheme::ClassicalRK4), 4, 40);
  test_scheme("ImplicitEuler1", ButcherTableau(RungeKuttaScheme::ImplicitEuler1), 1, 320);
  test_scheme("Trapezoidal2", ButcherTableau(RungeKuttaScheme::Trapezoidal2), 2, 40);
  test_scheme("SDIRK2", ButcherTableau(RungeKuttaScheme::SDIRK2), 2, 40);
  test_scheme("SDIRK3", ButcherTableau(RungeKuttaScheme::SDIRK3), 3, 40);
  test_scheme("RadauIIA3", ButcherTableau(RungeKuttaScheme::RadauIIA3), 3, 40);
  test_scheme("RadauIIA5", ButcherTableau(RungeKuttaScheme::RadauIIA5), 5, 5);
  // a tableau that is not in the list
  test_scheme("Ralston3",
              ButcherTableau({{0., 0., 0.}, {0.5, 0., 0.}, {0., 0.75, 0.}},
                             {2. / 9., 1. / 3., 4. / 9.},
                             {0., 0.5, 0.75}),
              3,
              40);

  std::cout << std::endl << "Wrong tableaus:" << std::endl;
  expect_error("sum of b", "sum of all b_i", []() {
    ButcherTableau({{0., 0.}, {1., 0.}}, {0.5, 0.4});
  });
  expect_error("c", "c_i has to be", []() {
    ButcherTableau({{0., 0.}, {1., 0.}}, {0.5, 0.5}, {0., 0.5});
  });
  expect_error("size of A", "row 1 of A", []() { ButcherTableau({{0., 0.}, {1.}}, {0.5, 0.5}); });
  expect_error("explicit class, implicit tableau", "not describe an explicit", []() {
    ExplicitRungeKutta(ButcherTableau(RungeKuttaScheme::SDIRK2), RungeKuttaData());
  });

  std::cout << std::endl << "Stiff ODE, lambda = 1000, time step size 0.1:" << std::endl;
  StiffODE const stiff_ode(1000.);
  for(RungeKuttaScheme const scheme : {RungeKuttaScheme::Heun2,
                                       RungeKuttaScheme::ImplicitEuler1,
                                       RungeKuttaScheme::SDIRK3,
                                       RungeKuttaScheme::RadauIIA5})
  {
    std::shared_ptr<RungeKuttaBase> runge_kutta = create_runge_kutta(ButcherTableau(scheme));

    // start with a perturbed solution
    VectorType y(1);
    y[0]                           = 2.0;
    unsigned int const n_sub_steps = runge_kutta->compute_n_sub_steps(stiff_ode, y, 0.0, 0.1);
    for(unsigned int n = 0; n < 10; ++n)
      runge_kutta->advance(stiff_ode, y, 0.1 * n, 0.1 * (n + 1));

    std::cout << to_string(runge_kutta->get_tableau().get_type()) << ": sub-steps " << n_sub_steps
              << ", error < 1e-4: " << (std::abs(y[0] - std::cos(1.0)) < 1.e-4 ? "yes" : "no")
              << std::endl;
  }
  expect_error("too many sub-steps", "Use an implicit scheme", [&]() {
    RungeKuttaData data;
    data.max_n_sub_steps = 10;
    VectorType y(1);
    create_runge_kutta(ButcherTableau(RungeKuttaScheme::Heun2), data)
      ->advance(stiff_ode, y, 0., 0.1);
  });
  expect_error("unstable explicit scheme", "not finite", [&]() {
    VectorType y(1);
    create_runge_kutta(ButcherTableau(RungeKuttaScheme::Heun2))
      ->advance(stiff_ode, y, 0., 100., 200);
  });

  std::cout << std::endl << "Repetition of a time step:" << std::endl;
  for(RungeKuttaScheme const scheme : {RungeKuttaScheme::SSPRK3, RungeKuttaScheme::SDIRK3})
  {
    std::shared_ptr<RungeKuttaBase> runge_kutta = create_runge_kutta(ButcherTableau(scheme));

    NonlinearODE const ode;
    VectorType         y_1 = NonlinearODE::solution(0.0), y_2(y_1), y_other(y_1);
    runge_kutta->advance(ode, y_1, 0.0, 0.2, 3);
    runge_kutta->advance(ode, y_other, 0.5, 1.5, 2);
    runge_kutta->advance(ode, y_2, 0.0, 0.2, 3);
    std::cout << to_string(runge_kutta->get_tableau().get_type())
              << ": identical: " << (y_1[0] == y_2[0] ? "yes" : "no") << std::endl;
  }

  return 0;
}
