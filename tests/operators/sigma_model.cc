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

/*
 * Compares the eddy viscosity of the Sigma turbulence model, which is based on
 * a closed formula for the singular values of the velocity gradient, with the
 * singular values computed by LAPACK in double precision. The velocity
 * gradients include those with (almost) identical or vanishing singular
 * values, for which the closed formula is sensitive to round-off errors.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <limits>
#include <random>

// deal.II
#include <deal.II/lac/lapack_full_matrix.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/viscosity_model_functions.h>

namespace ExaDG
{
unsigned int constexpr dim = 3;

double
compute_reference(dealii::Tensor<2, dim> const & gradient)
{
  dealii::LAPACKFullMatrix<double> matrix(dim);
  for(unsigned int i = 0; i < dim; ++i)
    for(unsigned int j = 0; j < dim; ++j)
      matrix(i, j) = gradient[i][j];
  matrix.compute_svd();

  double const s_1 = matrix.singular_value(0);
  double const s_2 = matrix.singular_value(1);
  double const s_3 = matrix.singular_value(2);

  return s_1 > 0.0 ? s_3 * (s_1 - s_2) * (s_2 - s_3) / (s_1 * s_1) : 0.0;
}

// Returns the maximum error relative to the norm of the velocity gradient.
template<typename Number>
double
compute_error(dealii::Tensor<2, dim> const & singular_values)
{
  IncNS::TurbulenceModelData data;
  data.turbulence_model = IncNS::TurbulenceEddyViscosityModel::Sigma;
  data.constant         = 1.0;

  std::mt19937                           generator(42);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);

  auto const random_rotation = [&]() {
    dealii::Tensor<2, dim> A;
    for(unsigned int i = 0; i < dim; ++i)
      for(unsigned int j = 0; j < dim; ++j)
        A[i][j] = distribution(generator);
    return dealii::project_onto_orthogonal_tensors(A);
  };

  double error = 0.0;
  for(unsigned int sample = 0; sample < 2000; ++sample)
  {
    // magnitudes from 1e-3 to 1e3
    double const                 scale = std::pow(10.0, 3.0 * distribution(generator));
    dealii::Tensor<2, dim> const gradient =
      scale * random_rotation() * singular_values * random_rotation();

    dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> gradient_vectorized;
    dealii::Tensor<2, dim>                                  gradient_rounded;
    for(unsigned int i = 0; i < dim; ++i)
    {
      for(unsigned int j = 0; j < dim; ++j)
      {
        gradient_vectorized[i][j] = static_cast<Number>(gradient[i][j]);
        gradient_rounded[i][j]    = static_cast<Number>(gradient[i][j]);
      }
    }

    dealii::VectorizedArray<Number> viscosity    = dealii::make_vectorized_array<Number>(0.0);
    dealii::VectorizedArray<Number> filter_width = dealii::make_vectorized_array<Number>(1.0);
    IncNS::ViscosityModels::add_turbulent_viscosity<dim, Number>(viscosity,
                                                                 filter_width,
                                                                 gradient_vectorized,
                                                                 data);

    for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
    {
      // a comparison with NaN is false, hence the negation
      double const e = std::abs(viscosity[v] - compute_reference(gradient_rounded)) / scale;
      if(not(e <= error))
        error = e;
    }
  }

  return error;
}

template<typename Number>
void
run()
{
  struct Case
  {
    std::string           name;
    std::array<double, 3> singular_values;
  };

  for(auto const & c :
      {Case{"distinct", {{1.0, 0.6, 0.2}}},
       Case{"identical", {{1.0, 1.0, 1.0}}},
       Case{"almost identical", {{1.0, 1.0 - 1.0e-4, 1.0 - 3.0e-4}}},
       Case{"identical up to single precision", {{1.0, 1.0 - 1.0e-7, 1.0 - 2.0e-7}}},
       Case{"two identical, large", {{1.0, 1.0, 0.3}}},
       Case{"two identical, small", {{1.0, 0.3, 0.3}}},
       Case{"two-dimensional", {{1.0, 0.5, 0.0}}},
       Case{"shear", {{1.0, 0.0, 0.0}}},
       Case{"zero", {{0.0, 0.0, 0.0}}}})
  {
    dealii::Tensor<2, dim> singular_values;
    for(unsigned int d = 0; d < dim; ++d)
      singular_values[d][d] = c.singular_values[d];

    double const error = compute_error<Number>(singular_values);

    // The smallest singular value is the square root of an eigenvalue.
    double const tolerance = 2.0 * std::sqrt(std::numeric_limits<Number>::epsilon());
    std::cout << "  " << c.name << ": " << (error <= tolerance ? "ok" : "FAILED") << std::endl;
    if(std::getenv("VERBOSE") != nullptr)
      std::cout << "    error " << error << ", tolerance " << tolerance << std::endl;
  }
}
} // namespace ExaDG

int
main()
{
  std::cout << "double:" << std::endl;
  ExaDG::run<double>();
  std::cout << "float:" << std::endl;
  ExaDG::run<float>();

  return 0;
}
