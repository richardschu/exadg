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

// ExaDG
#include <exadg/incompressible_navier_stokes/device/augmented_momentum_operator.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/solvers_and_preconditioners/portable/augmented_operator.h>

// C/C++
#include <map>
#include <vector>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_augmented_momentum_operator_device(
  AugmentedMomentumOperator<dim, Number> const & augmented_operator)
{
  typedef Portable::AugmentedOperator<dim, Number>                           Operator;
  typedef typename dealii::DoFHandler<dim>::active_cell_iterator             CellIterator;
  typedef std::map<typename Operator::CellIndex, dealii::FullMatrix<double>> Matrices;

  auto const base_operator =
    create_momentum_operator_device<dim, Number>(augmented_operator, false /* mixed_precision */);

  AugmentedMomentumOperatorData<dim> const & data = augmented_operator.get_augmentation_data();
  if(data.gamma == 0.0)
    return base_operator;

  auto const compute_blocks = [&augmented_operator]() {
    std::vector<typename Operator::Block> blocks;
    augmented_operator.for_each_divergence_block([&](CellIterator const &               Q,
                                                     CellIterator const &               c,
                                                     dealii::FullMatrix<double> const & block) {
      blocks.push_back({Q->global_active_cell_index(), c, block});
    });
    return blocks;
  };

  auto const get_inverse_mass = [&augmented_operator]() {
    Matrices matrices;
    augmented_operator.for_each_inverse_mass_matrix(
      [&](CellIterator const & Q, dealii::FullMatrix<double> const & matrix) {
        matrices[Q->global_active_cell_index()] = matrix;
      });
    return matrices;
  };

  return std::make_shared<Operator>(
    base_operator,
    augmented_operator.get_matrix_free().get_dof_handler(augmented_operator.get_dof_index()),
    data.gamma,
    compute_blocks,
    get_inverse_mass,
    [&augmented_operator]() { return augmented_operator.get_geometry_version(); },
    data.use_variable_viscosity_weighting);
}

template std::shared_ptr<Portable::OperatorBase<float>>
create_augmented_momentum_operator_device(AugmentedMomentumOperator<2, float> const &);
template std::shared_ptr<Portable::OperatorBase<float>>
create_augmented_momentum_operator_device(AugmentedMomentumOperator<3, float> const &);
template std::shared_ptr<Portable::OperatorBase<double>>
create_augmented_momentum_operator_device(AugmentedMomentumOperator<2, double> const &);
template std::shared_ptr<Portable::OperatorBase<double>>
create_augmented_momentum_operator_device(AugmentedMomentumOperator<3, double> const &);

} // namespace IncNS
} // namespace ExaDG
