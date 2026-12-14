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

// C/C++
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

// deal.II
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/operators/constraints.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/preconditioners/additive_schwarz_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_amg.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/spatial_discretization/operator_consistent_splitting.h>
#include <exadg/structure/spatial_discretization/operators/boundary_conditions.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace Structure
{
namespace
{
template<typename Number>
class IdentityPreconditioner : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  void
  vmult(VectorType & dst, VectorType const & src) const override
  {
    dst = src;
  }

  void
  update() override
  {
    this->update_needed = false;
  }
};

template<int dim, typename Number>
void
evaluate_scalar_traction_boundary_mass(
  dealii::LinearAlgebra::distributed::Vector<Number> &       dst,
  dealii::LinearAlgebra::distributed::Vector<Number> const & src,
  dealii::MatrixFree<dim, Number> const &                    mf,
  unsigned int const                                         dof_index,
  unsigned int const                                         quad_index,
  std::set<dealii::types::boundary_id> const &               traction_bids)
{
  dst                                     = static_cast<Number>(0.0);
  unsigned int const             n_inner  = mf.n_inner_face_batches();
  unsigned int const             n_bfaces = mf.n_boundary_face_batches();
  FaceIntegrator<dim, 1, Number> face_p(mf, true, dof_index, quad_index);

  for(unsigned int b = 0; b < n_bfaces; ++b)
  {
    unsigned int const               face = n_inner + b;
    dealii::types::boundary_id const bid  = mf.get_boundary_id(face);
    if(traction_bids.find(bid) == traction_bids.end())
      continue;

    face_p.reinit(face);
    face_p.gather_evaluate(src, dealii::EvaluationFlags::values);
    for(unsigned int q = 0; q < face_p.n_q_points; ++q)
      face_p.submit_value(face_p.get_value(q), q);
    face_p.integrate_scatter(dealii::EvaluationFlags::values, dst);
  }
  dst.compress(dealii::VectorOperation::add);
}

/*
 * Matrix-free symmetric positive-definite boundary L^2-projection operator on
 * the traction boundary pressure DoFs, acting as the identity on all remaining
 * pressure DoFs.
 */
template<int dim, typename Number>
class BoundaryMassProjectionMatrixFree
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  BoundaryMassProjectionMatrixFree(dealii::MatrixFree<dim, Number> const &      mf_in,
                                   unsigned int const                           dof_index_in,
                                   unsigned int const                           quad_index_in,
                                   std::set<dealii::types::boundary_id> const & bids_in,
                                   std::vector<unsigned char> const &           flags_in,
                                   dealii::AffineConstraints<Number> const &    constraints_in)
    : mf(mf_in),
      dof_index(dof_index_in),
      quad_index(quad_index_in),
      bids(bids_in),
      flags(flags_in),
      constraints(constraints_in)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    VectorType src_masked;
    src_masked.reinit(src, false);
    for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
    {
      if(flags[i] != 0)
        src_masked.local_element(i) = src.local_element(i);
    }
    constraints.distribute(src_masked);
    src_masked.update_ghost_values();

    evaluate_scalar_traction_boundary_mass<dim, Number>(
      dst, src_masked, mf, dof_index, quad_index, bids);

    for(unsigned int i = 0; i < dst.locally_owned_size(); ++i)
    {
      if(flags[i] == 0)
        dst.local_element(i) = src.local_element(i);
    }
  }

private:
  dealii::MatrixFree<dim, Number> const &      mf;
  unsigned int const                           dof_index;
  unsigned int const                           quad_index;
  std::set<dealii::types::boundary_id> const & bids;
  std::vector<unsigned char> const &           flags;
  dealii::AffineConstraints<Number> const &    constraints;
};

template<typename Number>
class VectorDiagonalPreconditioner
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  explicit VectorDiagonalPreconditioner(VectorType const & inv_diag_in) : inv_diag(inv_diag_in)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    for(unsigned int i = 0; i < dst.locally_owned_size(); ++i)
      dst.local_element(i) = inv_diag.local_element(i) * src.local_element(i);
  }

private:
  VectorType const & inv_diag;
};
} // namespace

template<int dim, typename Number>
SplittingMomentumOperator<dim, Number>::SplittingMomentumOperator()
  : parent(nullptr), current_cell(0), mass_factor(0.0), velocity_factor(0.0)
{
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &          matrix_free_in,
  dealii::AffineConstraints<Number> const &        constraints_in,
  OperatorBaseData const &                         data_in,
  OperatorConsistentSplitting<dim, Number> const * parent_in)
{
  parent = parent_in;
  Base::reinit(matrix_free_in, constraints_in, data_in);

  this->integrator_flags.cell_evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  this->integrator_flags.cell_integrate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::set_step_factors(double const mass_factor_in,
                                                         double const velocity_factor_in)
{
  mass_factor     = mass_factor_in;
  velocity_factor = velocity_factor_in;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                            unsigned int const cell) const
{
  (void)integrator;
  current_cell = cell;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  Parameters const & param    = parent->get_parameters();
  bool const         impl_cof = (param.splitting_cofactor_treatment == CofactorTreatment::Implicit);
  Number const       alpha_aug = static_cast<Number>(param.splitting_augmented_lagrangian_factor);
  Number const       gamma_gd  = static_cast<Number>(param.splitting_grad_div_parameter);
  Number const       m_fac     = static_cast<Number>(mass_factor);
  Number const       v_fac     = static_cast<Number>(velocity_factor);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    vector const du  = integrator.get_value(q);
    tensor const gdu = integrator.get_gradient(q);

    scalar const mu   = parent->get_mu_cell(current_cell, q);
    scalar const beta = alpha_aug * mu;

    tensor dP = mu * gdu;

    if(impl_cof or alpha_aug > static_cast<Number>(0.0))
    {
      tensor const & F_lin = parent->get_F_lin(current_cell, q);
      tensor const   dH    = compute_cofactor_directional_derivative<dim, scalar>(F_lin, gdu);

      if(impl_cof)
      {
        scalar const p_star = parent->get_p_star(current_cell, q);
        dP -= p_star * dH;
      }

      if(alpha_aug > static_cast<Number>(0.0))
      {
        tensor const & H_lin = parent->get_H_lin(current_cell, q);
        scalar const   J_lin = parent->get_J_lin(current_cell, q);
        scalar const   H_gdu = scalar_product(H_lin, gdu);
        dP += beta * (H_gdu * H_lin + (J_lin - static_cast<Number>(1.0)) * dH);
      }
    }

    if(gamma_gd > static_cast<Number>(0.0))
    {
      tensor const & H_mom = parent->get_H_mom(current_cell, q);
      scalar const   J_mom = parent->get_J_mom(current_cell, q);
      scalar const   H_gdu = scalar_product(H_mom, gdu);
      dP += (gamma_gd * v_fac / J_mom) * H_gdu * H_mom;
    }

    integrator.submit_value(m_fac * du, q);
    integrator.submit_gradient(dP, q);
  }
}

template<int dim, typename Number>
SplittingPressurePoissonOperator<dim, Number>::SplittingPressurePoissonOperator()
  : parent(nullptr), current_cell(0)
{
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &          matrix_free_in,
  dealii::AffineConstraints<Number> const &        constraints_in,
  OperatorBaseData const &                         data_in,
  OperatorConsistentSplitting<dim, Number> const * parent_in)
{
  parent = parent_in;
  Base::reinit(matrix_free_in, constraints_in, data_in);

  this->integrator_flags.cell_evaluate  = dealii::EvaluationFlags::gradients;
  this->integrator_flags.cell_integrate = dealii::EvaluationFlags::gradients;
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                                   unsigned int const cell) const
{
  (void)integrator;
  current_cell = cell;
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  Number const inv_rho0 = static_cast<Number>(1.0 / parent->get_parameters().density);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    tensor const & H    = parent->get_H_ppe(current_cell, q);
    vector const   Hg_p = H * integrator.get_gradient(q);
    integrator.submit_gradient(inv_rho0 * (transpose(H) * Hg_p), q);
  }
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_inhomogeneous_constrained_values(
  VectorType & solution) const
{
  VectorType const &                 bp    = parent->get_projected_boundary_pressure();
  std::vector<unsigned char> const & flags = parent->get_traction_boundary_dof_flags();

  for(unsigned int i = 0; i < solution.locally_owned_size(); ++i)
  {
    if(flags[i] != 0)
      solution.local_element(i) = bp.local_element(i);
  }

  unsigned int const                        dof_idx_inhom = this->get_dof_index_inhomogeneous();
  dealii::AffineConstraints<Number> const & constraints =
    this->matrix_free->get_affine_constraints(dof_idx_inhom);
  solution.zero_out_ghost_values();
  constraints.distribute(solution);
  solution.update_ghost_values();
}

template<int dim, typename Number>
OperatorConsistentSplitting<dim, Number>::OperatorConsistentSplitting(
  std::shared_ptr<Grid<dim> const>               grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>    mapping_in,
  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>     field_functions_in,
  std::shared_ptr<MaterialDescriptor const>      material_descriptor_in,
  Parameters const &                             param_in,
  MPI_Comm const &                               mpi_comm_in)
  : grid(grid_in),
    mapping(mapping_in),
    boundary_descriptor(boundary_descriptor_in),
    field_functions(field_functions_in),
    material_descriptor(material_descriptor_in),
    param(param_in),
    mpi_comm(mpi_comm_in),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_in) == 0),
    dof_handler_u(*grid_in->triangulation),
    dof_handler_p(*grid_in->triangulation),
    has_traction_boundary(false),
    dof_index_u(0),
    dof_index_u_inhom(1),
    dof_index_p(2),
    dof_index_p_inhom(3),
    quad_index(0),
    n_q_points_cell(0),
    n_q_points_face(0),
    active_u_star(nullptr),
    active_p_star(nullptr),
    active_u_hist_vel(nullptr),
    active_v_hist_acc(nullptr),
    active_gamma0(1.0),
    active_dt(1.0),
    active_time(0.0)
{
  initialize_dofs_and_constraints();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::initialize_dofs_and_constraints()
{
  unsigned int const deg_u = param.degree;
  unsigned int const deg_p =
    (param.pressure_degree == PressureDegree::EqualOrder) ? deg_u : std::max(1u, deg_u - 1u);

  fe_u = create_finite_element<dim>(param.grid.element_type, false /* is_dg */, dim, deg_u);
  fe_p = create_finite_element<dim>(param.grid.element_type, false /* is_dg */, 1, deg_p);

  dof_handler_u.distribute_dofs(*fe_u);
  dof_handler_p.distribute_dofs(*fe_p);

  // Displacement constraints
  affine_constraints_u_inhom.clear();
  add_hanging_node_and_periodicity_constraints(affine_constraints_u_inhom, *grid, dof_handler_u);
  affine_constraints_u.copy_from(affine_constraints_u_inhom);

  std::map<dealii::types::boundary_id, dealii::ComponentMask> map_bid_to_mask =
    boundary_descriptor->dirichlet_bc_component_mask;
  std::set<dealii::types::boundary_id> all_dirichlet_bids =
    boundary_descriptor->dirichlet_cached_bc;
  fill_keys_of_map_into_set(all_dirichlet_bids, boundary_descriptor->dirichlet_bc);
  fill_map_bid_to_mask_with_default_mask(map_bid_to_mask, all_dirichlet_bids);
  add_homogeneous_dirichlet_constraints(affine_constraints_u, dof_handler_u, map_bid_to_mask);

  if(not boundary_descriptor->dirichlet_normal_bc.empty())
  {
    dealii::AffineConstraints<Number> constraints_normal;
    constraints_normal.copy_from(affine_constraints_u);
    dealii::VectorTools::compute_no_normal_flux_constraints(
      dof_handler_u, 0, boundary_descriptor->dirichlet_normal_bc, constraints_normal, *mapping);
    for(auto const & line : constraints_normal.get_lines())
    {
      if(not affine_constraints_u.is_constrained(line.index))
      {
        affine_constraints_u.add_constraint(line.index, line.entries, line.inhomogeneity);
        affine_constraints_u_inhom.add_constraint(line.index, line.entries, line.inhomogeneity);
      }
    }
  }
  affine_constraints_u_inhom.close();
  affine_constraints_u.close();

  // Identify traction boundaries where pressure carries a Dirichlet condition.
  traction_boundary_ids.clear();
  fill_keys_of_map_into_set(traction_boundary_ids, boundary_descriptor->neumann_bc);
  for(auto const bid : boundary_descriptor->neumann_cached_bc)
    traction_boundary_ids.insert(bid);
  for(auto const & kv : boundary_descriptor->robin_bc)
    traction_boundary_ids.insert(kv.first);

  unsigned int local_has_traction = 0;
  for(auto const & cell : dof_handler_p.active_cell_iterators())
  {
    if(cell->is_locally_owned())
    {
      for(auto const f : cell->face_indices())
      {
        if(cell->face(f)->at_boundary() and
           traction_boundary_ids.find(cell->face(f)->boundary_id()) != traction_boundary_ids.end())
        {
          local_has_traction = 1;
        }
      }
    }
  }
  has_traction_boundary = (dealii::Utilities::MPI::max(local_has_traction, mpi_comm) > 0);

  // Pressure constraints: homogeneous Dirichlet on Gamma_N.
  affine_constraints_p_inhom.clear();
  add_hanging_node_and_periodicity_constraints(affine_constraints_p_inhom, *grid, dof_handler_p);
  affine_constraints_p.copy_from(affine_constraints_p_inhom);

  if(has_traction_boundary)
  {
    std::map<dealii::types::boundary_id, dealii::ComponentMask> p_dir_map;
    fill_map_bid_to_mask_with_default_mask(p_dir_map, traction_boundary_ids);
    add_homogeneous_dirichlet_constraints(affine_constraints_p, dof_handler_p, p_dir_map);
  }

  affine_constraints_p_inhom.close();
  affine_constraints_p.close();

  pcout << std::endl
        << "Consistent splitting finite element discretization:" << std::endl
        << std::endl;
  print_parameter(pcout, "displacement degree k_u", deg_u);
  print_parameter(pcout, "pressure degree k_p", deg_p);
  print_parameter(pcout, "displacement DoFs", dof_handler_u.n_dofs());
  print_parameter(pcout, "pressure DoFs", dof_handler_p.n_dofs());
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::setup()
{
  matrix_free_data = std::make_shared<MatrixFreeData<dim, Number>>();

  MappingFlags flags;
  flags.cells = dealii::update_values | dealii::update_gradients | dealii::update_JxW_values |
                dealii::update_quadrature_points;
  flags.boundary_faces = dealii::update_values | dealii::update_gradients |
                         dealii::update_JxW_values | dealii::update_normal_vectors |
                         dealii::update_quadrature_points;
  matrix_free_data->append_mapping_flags(flags);

  matrix_free_data->insert_dof_handler(&dof_handler_u, "u_hom");
  matrix_free_data->insert_constraint(&affine_constraints_u, "u_hom");

  matrix_free_data->insert_dof_handler(&dof_handler_u, "u_inhom");
  matrix_free_data->insert_constraint(&affine_constraints_u_inhom, "u_inhom");

  matrix_free_data->insert_dof_handler(&dof_handler_p, "p_hom");
  matrix_free_data->insert_constraint(&affine_constraints_p, "p_hom");

  matrix_free_data->insert_dof_handler(&dof_handler_p, "p_inhom");
  matrix_free_data->insert_constraint(&affine_constraints_p_inhom, "p_inhom");

  std::shared_ptr<dealii::Quadrature<dim>> quad =
    create_quadrature<dim>(param.grid.element_type, param.degree + 2);
  matrix_free_data->insert_quadrature(*quad, "quad_split");

  dof_index_u       = matrix_free_data->get_dof_index("u_hom");
  dof_index_u_inhom = matrix_free_data->get_dof_index("u_inhom");
  dof_index_p       = matrix_free_data->get_dof_index("p_hom");
  dof_index_p_inhom = matrix_free_data->get_dof_index("p_inhom");
  quad_index        = matrix_free_data->get_quad_index("quad_split");

  matrix_free = std::make_shared<dealii::MatrixFree<dim, Number>>();
  matrix_free->reinit(*mapping,
                      matrix_free_data->get_dof_handler_vector(),
                      matrix_free_data->get_constraint_vector(),
                      matrix_free_data->get_quadrature_vector(),
                      matrix_free_data->data);

  n_q_points_cell = matrix_free->get_n_q_points(quad_index);
  n_q_points_face = matrix_free->get_n_q_points_face(quad_index);

  unsigned int const total_cell_q = matrix_free->n_cell_batches() * n_q_points_cell;
  F_lin_q.resize(total_cell_q);
  H_lin_q.resize(total_cell_q);
  J_lin_q.resize(total_cell_q);
  H_mom_q.resize(total_cell_q);
  J_mom_q.resize(total_cell_q);
  p_star_q.resize(total_cell_q);
  H_ppe_q.resize(total_cell_q);

  initialize_material_coefficients();

  // Unconstrained vector inverse mass operator for C^0 stress recovery.
  for(unsigned int d = 0; d < dim; ++d)
    matrix_free->initialize_dof_vector(projected_stress_rows[d], dof_index_u_inhom);

  InverseMassOperatorData<Number> inv_mass_data;
  inv_mass_data.dof_index                       = dof_index_u_inhom;
  inv_mass_data.quad_index                      = quad_index;
  inv_mass_data.parameters.implementation_type  = InverseMassType::GlobalKrylovSolver;
  inv_mass_data.parameters.preconditioner       = PreconditionerMass::PointJacobi;
  inv_mass_data.parameters.solver_data.abs_tol  = 1.e-14;
  inv_mass_data.parameters.solver_data.rel_tol  = 1.e-11;
  inv_mass_data.parameters.solver_data.max_iter = 500;
  inverse_mass_u_unconstrained.initialize(*matrix_free, inv_mass_data, &affine_constraints_u_inhom);

  // Traction-boundary pressure L^2 projection setup.
  matrix_free->initialize_dof_vector(projected_boundary_pressure, dof_index_p_inhom);
  is_traction_boundary_dof.assign(projected_boundary_pressure.locally_owned_size(), 0);

  if(has_traction_boundary)
  {
    dealii::IndexSet const bset = dealii::DoFTools::extract_boundary_dofs(dof_handler_p,
                                                                          dealii::ComponentMask(),
                                                                          traction_boundary_ids);
    auto const &           part = projected_boundary_pressure.get_partitioner();
    for(auto const global_idx : bset)
    {
      if(part->in_local_range(global_idx))
        is_traction_boundary_dof[part->global_to_local(global_idx)] = 1;
    }

    VectorType ones, row_sum;
    matrix_free->initialize_dof_vector(ones, dof_index_p_inhom);
    matrix_free->initialize_dof_vector(row_sum, dof_index_p_inhom);
    ones = static_cast<Number>(1.0);
    ones.update_ghost_values();
    evaluate_scalar_traction_boundary_mass<dim, Number>(
      row_sum, ones, *matrix_free, dof_index_p_inhom, quad_index, traction_boundary_ids);

    matrix_free->initialize_dof_vector(boundary_mass_p_inv_diag, dof_index_p_inhom);
    for(unsigned int i = 0; i < boundary_mass_p_inv_diag.locally_owned_size(); ++i)
    {
      Number const val = std::abs(row_sum.local_element(i));
      if(is_traction_boundary_dof[i] != 0 and val > static_cast<Number>(1.e-12))
        boundary_mass_p_inv_diag.local_element(i) = static_cast<Number>(1.0) / val;
      else
        boundary_mass_p_inv_diag.local_element(i) = static_cast<Number>(1.0);
    }
  }

  // Momentum operator, preconditioner, and Newton solver.
  OperatorBaseData mom_data;
  mom_data.dof_index               = dof_index_u;
  mom_data.dof_index_inhomogeneous = dof_index_u_inhom;
  mom_data.quad_index              = quad_index;
  mom_data.operator_is_singular    = false;
  momentum_operator.initialize(*matrix_free, affine_constraints_u, mom_data, this);

  if(param.preconditioner == Preconditioner::None)
  {
    momentum_preconditioner = std::make_shared<IdentityPreconditioner<Number>>();
  }
  else if(param.preconditioner == Preconditioner::PointJacobi or
          param.preconditioner == Preconditioner::Multigrid)
  {
    momentum_preconditioner =
      std::make_shared<JacobiPreconditioner<SplittingMomentumOperator<dim, Number>>>(
        momentum_operator, false);
  }
  else if(param.preconditioner == Preconditioner::AdditiveSchwarz)
  {
    momentum_preconditioner =
      std::make_shared<AdditiveSchwarzPreconditioner<SplittingMomentumOperator<dim, Number>>>(
        momentum_operator, false);
  }
  else if(param.preconditioner == Preconditioner::AMG)
  {
    momentum_preconditioner =
      std::make_shared<PreconditionerAMG<SplittingMomentumOperator<dim, Number>, Number>>(
        momentum_operator, false, param.multigrid_data.coarse_problem.amg_data);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Momentum preconditioner not supported."));
  }

  SolverData mom_solver_data = param.solver_data;
  if(mom_solver_data.linear_solver == LinearSolver::Undefined)
    mom_solver_data.linear_solver = LinearSolver::GMRES;

  momentum_linear_solver =
    std::make_shared<Krylov::KrylovSolver<SplittingMomentumOperator<dim, Number>,
                                          PreconditionerBase<Number>,
                                          VectorType>>(momentum_operator,
                                                       *momentum_preconditioner,
                                                       mom_solver_data,
                                                       param.preconditioner != Preconditioner::None,
                                                       false,
                                                       false);

  momentum_residual_wrapper   = std::make_unique<MomentumResidualWrapper>(*this);
  momentum_linearized_wrapper = std::make_unique<MomentumLinearizedWrapper>(*this);
  momentum_newton_solver =
    std::make_shared<Newton::Solver<VectorType,
                                    MomentumResidualWrapper,
                                    MomentumLinearizedWrapper,
                                    Krylov::SolverBase<VectorType>>>(param.newton_solver_data,
                                                                     *momentum_residual_wrapper,
                                                                     *momentum_linearized_wrapper,
                                                                     *momentum_linear_solver);

  // Pressure Poisson operator, preconditioner, and CG solver.
  OperatorBaseData ppe_data;
  ppe_data.dof_index               = dof_index_p;
  ppe_data.dof_index_inhomogeneous = dof_index_p_inhom;
  ppe_data.quad_index              = quad_index;
  ppe_data.operator_is_singular    = not has_traction_boundary;
  ppe_operator.initialize(*matrix_free, affine_constraints_p, ppe_data, this);

  if(param.pressure_preconditioner == Preconditioner::None)
  {
    ppe_preconditioner = std::make_shared<IdentityPreconditioner<Number>>();
  }
  else if(param.pressure_preconditioner == Preconditioner::PointJacobi or
          param.pressure_preconditioner == Preconditioner::Multigrid)
  {
    ppe_preconditioner =
      std::make_shared<JacobiPreconditioner<SplittingPressurePoissonOperator<dim, Number>>>(
        ppe_operator, false);
  }
  else if(param.pressure_preconditioner == Preconditioner::AdditiveSchwarz)
  {
    ppe_preconditioner = std::make_shared<
      AdditiveSchwarzPreconditioner<SplittingPressurePoissonOperator<dim, Number>>>(ppe_operator,
                                                                                    false);
  }
  else if(param.pressure_preconditioner == Preconditioner::AMG)
  {
    ppe_preconditioner =
      std::make_shared<PreconditionerAMG<SplittingPressurePoissonOperator<dim, Number>, Number>>(
        ppe_operator, false, param.multigrid_data.coarse_problem.amg_data);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Pressure preconditioner not supported."));
  }

  SolverData p_solver_data = param.pressure_solver_data;
  if(p_solver_data.linear_solver == LinearSolver::Undefined)
    p_solver_data.linear_solver = LinearSolver::CG;

  ppe_linear_solver =
    std::make_shared<Krylov::KrylovSolver<SplittingPressurePoissonOperator<dim, Number>,
                                          PreconditionerBase<Number>,
                                          VectorType>>(ppe_operator,
                                                       *ppe_preconditioner,
                                                       p_solver_data,
                                                       param.pressure_preconditioner !=
                                                         Preconditioner::None,
                                                       false,
                                                       false);
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::initialize_material_coefficients()
{
  mu_cell_q.resize(matrix_free->n_cell_batches() * n_q_points_cell);
  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u, quad_index);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      auto const Xq     = int_u.quadrature_point(q);
      scalar     mu_vec = dealii::make_vectorized_array<Number>(0.0);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        auto const cell_it = matrix_free->get_cell_iterator(cell, v, dof_index_u);
        auto const mat_it  = material_descriptor->find(cell_it->material_id());
        AssertThrow(mat_it != material_descriptor->end(),
                    dealii::ExcMessage("Material ID not found in MaterialDescriptor."));
        AssertThrow(mat_it->second->type == MaterialType::IncompressibleNeoHookean,
                    dealii::ExcMessage("Consistent splitting currently requires "
                                       "MaterialType::IncompressibleNeoHookean."));
        auto const nh_data =
          std::static_pointer_cast<IncompressibleNeoHookeanData<dim>>(mat_it->second);

        if(nh_data->shear_modulus_function != nullptr)
        {
          dealii::Point<dim> pt;
          for(unsigned int d = 0; d < dim; ++d)
            pt[d] = Xq[d][v];
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus_function->value(pt));
        }
        else
        {
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus);
        }
      }
      if(n_lanes > 0)
      {
        for(unsigned int v = n_lanes; v < scalar::size(); ++v)
          mu_vec[v] = mu_vec[0];
      }
      mu_cell_q[cell * n_q_points_cell + q] = mu_vec;
    }
  }

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();
  mu_bface_q.resize(n_bfaces * n_q_points_face);

  FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u, quad_index);
  for(unsigned int b = 0; b < n_bfaces; ++b)
  {
    unsigned int const face = n_inner + b;
    face_u.reinit(face);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < n_q_points_face; ++q)
    {
      auto const Xq     = face_u.quadrature_point(q);
      scalar     mu_vec = dealii::make_vectorized_array<Number>(0.0);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        auto const [cell_it, f_no] = matrix_free->get_face_iterator(face, v, true, dof_index_u);
        (void)f_no;
        auto const mat_it = material_descriptor->find(cell_it->material_id());
        auto const nh_data =
          std::static_pointer_cast<IncompressibleNeoHookeanData<dim>>(mat_it->second);
        if(nh_data->shear_modulus_function != nullptr)
        {
          dealii::Point<dim> pt;
          for(unsigned int d = 0; d < dim; ++d)
            pt[d] = Xq[d][v];
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus_function->value(pt));
        }
        else
        {
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus);
        }
      }
      if(n_lanes > 0)
      {
        for(unsigned int v = n_lanes; v < scalar::size(); ++v)
          mu_vec[v] = mu_vec[0];
      }
      mu_bface_q[b * n_q_points_face + q] = mu_vec;
    }
  }
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::initialize_dof_vector_displacement(VectorType & vec) const
{
  matrix_free->initialize_dof_vector(vec, dof_index_u);
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::initialize_dof_vector_pressure(VectorType & vec) const
{
  matrix_free->initialize_dof_vector(vec, dof_index_p);
}

template<int dim, typename Number>
bool
OperatorConsistentSplitting<dim, Number>::has_initial_pressure_function() const
{
  return (field_functions->initial_pressure != nullptr);
}

template<int dim, typename Number>
bool
OperatorConsistentSplitting<dim, Number>::is_pressure_singular() const
{
  return (not has_traction_boundary);
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
OperatorConsistentSplitting<dim, Number>::get_dof_handler_displacement() const
{
  return dof_handler_u;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
OperatorConsistentSplitting<dim, Number>::get_dof_handler_pressure() const
{
  return dof_handler_p;
}

template<int dim, typename Number>
dealii::types::global_dof_index
OperatorConsistentSplitting<dim, Number>::get_number_of_dofs() const
{
  return dof_handler_u.n_dofs() + dof_handler_p.n_dofs();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::prescribe_initial_conditions(VectorType & displacement,
                                                                       VectorType & velocity,
                                                                       VectorType & pressure,
                                                                       double const time) const
{
  if(field_functions->initial_displacement != nullptr)
  {
    field_functions->initial_displacement->set_time(time);
    Utilities::interpolate(*mapping,
                           dof_handler_u,
                           *field_functions->initial_displacement,
                           displacement);
  }
  else
  {
    displacement = static_cast<Number>(0.0);
  }
  set_displacement_inhomogeneous_bc(displacement, time);

  if(field_functions->initial_velocity != nullptr)
  {
    field_functions->initial_velocity->set_time(time);
    Utilities::interpolate(*mapping, dof_handler_u, *field_functions->initial_velocity, velocity);
  }
  else
  {
    velocity = static_cast<Number>(0.0);
  }
  velocity.zero_out_ghost_values();
  affine_constraints_u_inhom.distribute(velocity);
  velocity.update_ghost_values();

  if(field_functions->initial_pressure != nullptr)
  {
    field_functions->initial_pressure->set_time(time);
    Utilities::interpolate(*mapping, dof_handler_p, *field_functions->initial_pressure, pressure);
  }
  else
  {
    pressure = static_cast<Number>(0.0);
  }
  pressure.zero_out_ghost_values();
  affine_constraints_p_inhom.distribute(pressure);
  pressure.update_ghost_values();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::set_displacement_inhomogeneous_bc(VectorType & u,
                                                                            double const time) const
{
  std::map<dealii::types::global_dof_index, double> boundary_values;
  for(auto const & dbc : boundary_descriptor->dirichlet_bc)
  {
    dbc.second->set_time(time);
    dealii::ComponentMask const mask =
      boundary_descriptor->dirichlet_bc_component_mask.find(dbc.first)->second;
    dealii::VectorTools::interpolate_boundary_values(
      *mapping, dof_handler_u, dbc.first, *dbc.second, boundary_values, mask);
  }

  for(auto const & kv : boundary_values)
  {
    if(u.get_partitioner()->in_local_range(kv.first))
      u[kv.first] = static_cast<Number>(kv.second);
  }

  u.zero_out_ghost_values();
  affine_constraints_u_inhom.distribute(u);
  u.update_ghost_values();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::set_momentum_linearization(VectorType const & u_lin)
{
  VectorType u_eval;
  u_eval.reinit(u_lin, true);
  u_eval.copy_locally_owned_data_from(u_lin);
  u_eval.update_ghost_values();

  bool const extrap_cof = (param.splitting_cofactor_treatment == CofactorTreatment::Extrapolated);

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_ustar(*matrix_free, dof_index_u_inhom, quad_index);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_eval, dealii::EvaluationFlags::gradients);

    if(extrap_cof)
    {
      int_ustar.reinit(cell);
      int_ustar.gather_evaluate(*active_u_star, dealii::EvaluationFlags::gradients);
    }

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;
      tensor const       F   = compute_F<dim, Number>(int_u.get_gradient(q));
      tensor const       H   = compute_cofactor<dim, scalar>(F);
      scalar const       J   = determinant(F);

      F_lin_q[idx] = F;
      H_lin_q[idx] = H;
      J_lin_q[idx] = J;

      if(extrap_cof)
      {
        tensor const F_s = compute_F<dim, Number>(int_ustar.get_gradient(q));
        H_mom_q[idx]     = compute_cofactor<dim, scalar>(F_s);
        J_mom_q[idx] = std::max(dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3)),
                                determinant(F_s));
      }
      else
      {
        H_mom_q[idx] = H;
        J_mom_q[idx] =
          std::max(dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3)), J);
      }
    }
  }
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::evaluate_momentum_residual(
  VectorType &       dst,
  VectorType const & u_trial) const
{
  VectorType u_eval;
  u_eval.reinit(u_trial, true);
  u_eval.copy_locally_owned_data_from(u_trial);
  u_eval.update_ghost_values();

  dst = static_cast<Number>(0.0);

  Number const rho0      = static_cast<Number>(param.density);
  Number const damp_c    = param.weak_damping_active ?
                             static_cast<Number>(param.density * param.weak_damping_coefficient) :
                             static_cast<Number>(0.0);
  Number const g0_dt     = static_cast<Number>(active_gamma0 / active_dt);
  Number const alpha_aug = static_cast<Number>(param.splitting_augmented_lagrangian_factor);
  Number const gamma_gd  = static_cast<Number>(param.splitting_grad_div_parameter);
  bool const   extrap_c  = (param.splitting_cofactor_treatment == CofactorTreatment::Extrapolated);

  CellIntegrator<dim, dim, Number> int_u_in(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_ustar(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_uhist(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_vhist(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_u_out(*matrix_free, dof_index_u, quad_index);

  auto const eval_val_grad = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u_in.reinit(cell);
    int_u_in.gather_evaluate(u_eval, eval_val_grad);

    int_uhist.reinit(cell);
    int_uhist.gather_evaluate(*active_u_hist_vel,
                              gamma_gd > static_cast<Number>(0.0) ?
                                eval_val_grad :
                                dealii::EvaluationFlags::values);

    int_vhist.reinit(cell);
    int_vhist.gather_evaluate(*active_v_hist_acc, dealii::EvaluationFlags::values);

    if(extrap_c)
    {
      int_ustar.reinit(cell);
      int_ustar.gather_evaluate(*active_u_star, dealii::EvaluationFlags::gradients);
    }

    int_u_out.reinit(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;

      vector const u_q = int_u_in.get_value(q);
      vector const v_q = g0_dt * u_q + int_uhist.get_value(q);
      vector const a_q = g0_dt * v_q + int_vhist.get_value(q);

      tensor const F_np = compute_F<dim, Number>(int_u_in.get_gradient(q));
      tensor const H_np = compute_cofactor<dim, scalar>(F_np);
      scalar const J_np = determinant(F_np);

      tensor H_m = H_np;
      scalar J_m =
        std::max(dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3)), J_np);
      if(extrap_c)
      {
        tensor const F_s = compute_F<dim, Number>(int_ustar.get_gradient(q));
        H_m              = compute_cofactor<dim, scalar>(F_s);
        J_m = std::max(dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3)),
                       determinant(F_s));
      }

      scalar const mu     = mu_cell_q[idx];
      scalar const p_star = p_star_q[idx];
      tensor       P_tot  = mu * F_np - p_star * H_m;

      if(alpha_aug > static_cast<Number>(0.0))
        P_tot += (alpha_aug * mu) * (J_np - static_cast<Number>(1.0)) * H_np;

      if(gamma_gd > static_cast<Number>(0.0))
      {
        tensor const gV_q = g0_dt * int_u_in.get_gradient(q) + int_uhist.get_gradient(q);
        P_tot += (gamma_gd / J_m) * scalar_product(H_m, gV_q) * H_m;
      }

      vector f_body;
      if(param.body_force and field_functions->right_hand_side != nullptr)
      {
        f_body = FunctionEvaluator<1, dim, Number>::value(*(field_functions->right_hand_side),
                                                          int_u_in.quadrature_point(q),
                                                          active_time);
        if(param.pull_back_body_force)
          f_body *= J_np;
      }

      int_u_out.submit_value(rho0 * a_q + damp_c * v_q - f_body, q);
      int_u_out.submit_gradient(P_tot, q);
    }

    int_u_out.integrate_scatter(eval_val_grad, dst);
  }

  // Neumann and Robin traction boundary contributions.
  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();
  if(n_bfaces > 0 and has_traction_boundary)
  {
    FaceIntegrator<dim, dim, Number> face_u_in(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, dim, Number> face_u_out(*matrix_free, true, dof_index_u, quad_index);

    for(unsigned int b = 0; b < n_bfaces; ++b)
    {
      unsigned int const               face  = n_inner + b;
      dealii::types::boundary_id const bid   = matrix_free->get_boundary_id(face);
      BoundaryType const               btype = boundary_descriptor->get_boundary_type(bid);

      if(btype == BoundaryType::Neumann or btype == BoundaryType::NeumannCached or
         btype == BoundaryType::RobinSpringDashpotPressure)
      {
        face_u_out.reinit(face);
        if(param.pull_back_traction)
        {
          face_u_in.reinit(face);
          face_u_in.gather_evaluate(u_eval, dealii::EvaluationFlags::gradients);
        }

        for(unsigned int q = 0; q < n_q_points_face; ++q)
        {
          vector tr = calculate_neumann_value<dim, Number>(
            q, face_u_out, btype, bid, boundary_descriptor, active_time);

          if(param.pull_back_traction)
          {
            tensor const F_f = compute_F<dim, Number>(face_u_in.get_gradient(q));
            vector const h_f = compute_cofactor<dim, scalar>(F_f) * face_u_out.normal_vector(q);
            tr *= h_f.norm();
          }

          face_u_out.submit_value(-tr, q);
        }

        face_u_out.integrate_scatter(dealii::EvaluationFlags::values, dst);
      }
    }
  }

  dst.compress(dealii::VectorOperation::add);
  momentum_operator.set_constrained_dofs_to_zero(dst);
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
OperatorConsistentSplitting<dim, Number>::solve_momentum_step(VectorType &       u_np,
                                                              VectorType const & u_star,
                                                              VectorType const & p_star,
                                                              VectorType const & u_hist_vel,
                                                              VectorType const & v_hist_acc,
                                                              double const       gamma0,
                                                              double const       dt,
                                                              double const       time,
                                                              bool const         update_prec)
{
  active_u_star     = &u_star;
  active_p_star     = &p_star;
  active_u_hist_vel = &u_hist_vel;
  active_v_hist_acc = &v_hist_acc;
  active_gamma0     = gamma0;
  active_dt         = dt;
  active_time       = time;

  active_u_star->update_ghost_values();
  active_p_star->update_ghost_values();
  active_u_hist_vel->update_ghost_values();
  active_v_hist_acc->update_ghost_values();

  // Cache extrapolated pressure p^*(X_q) at cell quadrature points.
  CellIntegrator<dim, 1, Number> int_p(*matrix_free, dof_index_p_inhom, quad_index);
  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_p.reinit(cell);
    int_p.gather_evaluate(p_star, dealii::EvaluationFlags::values);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
      p_star_q[cell * n_q_points_cell + q] = int_p.get_value(q);
  }

  double const vel_fac  = gamma0 / dt;
  double       mass_fac = param.density * vel_fac * vel_fac;
  if(param.weak_damping_active)
    mass_fac += param.density * param.weak_damping_coefficient * vel_fac;
  momentum_operator.set_step_factors(mass_fac, vel_fac);

  set_displacement_inhomogeneous_bc(u_np, time);

  Newton::UpdateData update_data;
  update_data.do_update = update_prec;
  update_data.update_every_newton_iter =
    std::max(1u, param.update_preconditioner_every_newton_iterations);

  auto const stats = momentum_newton_solver->solve(u_np, update_data);

  set_displacement_inhomogeneous_bc(u_np, time);
  return stats;
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::recover_projected_elastic_stress(VectorType const & u_np)
{
  u_np.update_ghost_values();

  std::array<VectorType, dim> rhs_rows;
  for(unsigned int a = 0; a < dim; ++a)
    matrix_free->initialize_dof_vector(rhs_rows[a], dof_index_u_inhom);

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  std::array<std::unique_ptr<CellIntegrator<dim, dim, Number>>, dim> int_out;
  for(unsigned int a = 0; a < dim; ++a)
  {
    int_out[a] = std::make_unique<CellIntegrator<dim, dim, Number>>(*matrix_free,
                                                                    dof_index_u_inhom,
                                                                    quad_index);
  }

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
    for(unsigned int a = 0; a < dim; ++a)
      int_out[a]->reinit(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;
      tensor const       F   = compute_F<dim, Number>(int_u.get_gradient(q));
      H_ppe_q[idx]           = compute_cofactor<dim, scalar>(F);

      tensor const Pe = mu_cell_q[idx] * F;
      for(unsigned int a = 0; a < dim; ++a)
      {
        vector row_a;
        for(unsigned int b = 0; b < dim; ++b)
          row_a[b] = Pe[a][b];
        int_out[a]->submit_value(row_a, q);
      }
    }

    for(unsigned int a = 0; a < dim; ++a)
      int_out[a]->integrate_scatter(dealii::EvaluationFlags::values, rhs_rows[a]);
  }

  for(unsigned int a = 0; a < dim; ++a)
  {
    rhs_rows[a].compress(dealii::VectorOperation::add);
    inverse_mass_u_unconstrained.apply(projected_stress_rows[a], rhs_rows[a]);
    projected_stress_rows[a].zero_out_ghost_values();
    affine_constraints_u_inhom.distribute(projected_stress_rows[a]);
    projected_stress_rows[a].update_ghost_values();
  }
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::compute_traction_boundary_pressure(
  VectorType const & u_np,
  double const       time)
{
  projected_boundary_pressure = static_cast<Number>(0.0);
  if(not has_traction_boundary)
    return;

  u_np.update_ghost_values();

  VectorType brhs;
  matrix_free->initialize_dof_vector(brhs, dof_index_p_inhom);

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();

  FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u_inhom, quad_index);
  FaceIntegrator<dim, 1, Number>   face_p(*matrix_free, true, dof_index_p_inhom, quad_index);

  for(unsigned int b = 0; b < n_bfaces; ++b)
  {
    unsigned int const               face = n_inner + b;
    dealii::types::boundary_id const bid  = matrix_free->get_boundary_id(face);
    if(traction_boundary_ids.find(bid) == traction_boundary_ids.end())
      continue;

    BoundaryType const btype = boundary_descriptor->get_boundary_type(bid);

    face_u.reinit(face);
    face_u.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
    face_p.reinit(face);

    for(unsigned int q = 0; q < n_q_points_face; ++q)
    {
      tensor const F  = compute_F<dim, Number>(face_u.get_gradient(q));
      tensor const H  = compute_cofactor<dim, scalar>(F);
      vector const N  = face_u.normal_vector(q);
      vector const h  = H * N;
      scalar const h2 = std::max(dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-12)),
                                 h.norm_square());
      scalar const mu = mu_bface_q[b * n_q_points_face + q];

      vector t0 =
        calculate_neumann_value<dim, Number>(q, face_u, btype, bid, boundary_descriptor, time);
      if(param.pull_back_traction)
        t0 *= h.norm();

      scalar gp;
      if(param.splitting_isochoric_traction_bc)
      {
        // Proposition 1: rank-one normal projection onto {det(F_tilde) = 1}.
        gp = (mu - t0 * h) / h2;
      }
      else
      {
        gp = ((mu * (F * N) - t0) * h) / h2;
      }

      face_p.submit_value(gp, q);
    }

    face_p.integrate_scatter(dealii::EvaluationFlags::values, brhs);
  }

  brhs.compress(dealii::VectorOperation::add);
  for(unsigned int i = 0; i < brhs.locally_owned_size(); ++i)
  {
    if(is_traction_boundary_dof[i] == 0)
      brhs.local_element(i) = static_cast<Number>(0.0);
  }

  BoundaryMassProjectionMatrixFree<dim, Number> bproj_op(*matrix_free,
                                                         dof_index_p_inhom,
                                                         quad_index,
                                                         traction_boundary_ids,
                                                         is_traction_boundary_dof,
                                                         affine_constraints_p_inhom);
  VectorDiagonalPreconditioner<Number>          bproj_prec(boundary_mass_p_inv_diag);

  double const rhs_norm = brhs.l2_norm();
  if(rhs_norm > 0.0)
  {
    dealii::SolverControl        sc(300, std::max(1.e-13, 1.e-11 * rhs_norm));
    dealii::SolverCG<VectorType> cg(sc);
    cg.solve(bproj_op, projected_boundary_pressure, brhs, bproj_prec);
  }
  projected_boundary_pressure.zero_out_ghost_values();
  affine_constraints_p_inhom.distribute(projected_boundary_pressure);
  projected_boundary_pressure.update_ghost_values();
}

template<int dim, typename Number>
unsigned int
OperatorConsistentSplitting<dim, Number>::solve_pressure_step(VectorType &       p_np,
                                                              VectorType const & u_np,
                                                              VectorType const & v_np,
                                                              VectorType const & bdf_boundary_acc,
                                                              double const       dt,
                                                              double const       time,
                                                              bool const         include_stab,
                                                              bool const         update_prec)
{
  u_np.update_ghost_values();
  v_np.update_ghost_values();
  bdf_boundary_acc.update_ghost_values();

  // 1. Update H_ppe_q and C^0-projected elastic stress rows Pi_h^{(a)}.
  recover_projected_elastic_stress(u_np);

  // 2. Project consistent traction-boundary pressure trace onto Gamma_N.
  compute_traction_boundary_pressure(u_np, time);

  // 3. Assemble matrix-free weak PPE right-hand side.
  VectorType rhs_p;
  initialize_dof_vector_pressure(rhs_p);
  rhs_p = static_cast<Number>(0.0);

  Number const inv_rho0  = static_cast<Number>(1.0 / param.density);
  Number const damp_rate = param.weak_damping_active ?
                             static_cast<Number>(param.weak_damping_coefficient) :
                             static_cast<Number>(0.0);
  Number const c1_dt     = include_stab ? static_cast<Number>(param.splitting_leray_factor / dt) :
                                          static_cast<Number>(0.0);
  Number const c0_dt2    = include_stab ?
                             static_cast<Number>(param.splitting_volume_penalty_factor / (dt * dt)) :
                             static_cast<Number>(0.0);

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_v(*matrix_free, dof_index_u_inhom, quad_index);
  std::array<std::unique_ptr<CellIntegrator<dim, dim, Number>>, dim> int_pi;
  for(unsigned int a = 0; a < dim; ++a)
  {
    int_pi[a] = std::make_unique<CellIntegrator<dim, dim, Number>>(*matrix_free,
                                                                   dof_index_u_inhom,
                                                                   quad_index);
  }
  CellIntegrator<dim, 1, Number> int_p_out(*matrix_free, dof_index_p, quad_index);

  auto const p_int_flags = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);

    int_v.reinit(cell);
    int_v.gather_evaluate(v_np,
                          dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);

    for(unsigned int a = 0; a < dim; ++a)
    {
      int_pi[a]->reinit(cell);
      int_pi[a]->gather_evaluate(projected_stress_rows[a], dealii::EvaluationFlags::gradients);
    }

    int_p_out.reinit(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;
      tensor const       F   = compute_F<dim, Number>(int_u.get_gradient(q));
      scalar const       J   = determinant(F);
      tensor const &     H   = H_ppe_q[idx];
      tensor const       gV  = int_v.get_gradient(q);
      vector const       V_q = int_v.get_value(q);

      vector div_Pe;
      for(unsigned int a = 0; a < dim; ++a)
        div_Pe[a] = int_pi[a]->get_divergence(q);

      vector f_body;
      if(param.body_force and field_functions->right_hand_side != nullptr)
      {
        f_body = FunctionEvaluator<1, dim, Number>::value(*(field_functions->right_hand_side),
                                                          int_u.quadrature_point(q),
                                                          time);
        if(param.pull_back_body_force)
          f_body *= J;
      }

      vector const Ae = inv_rho0 * (div_Pe + f_body) - damp_rate * V_q;

      scalar vol_source = dealii::make_vectorized_array<Number>(0.0);
      if(param.splitting_include_geometric_rate)
      {
        tensor const dH = compute_cofactor_directional_derivative<dim, scalar>(F, gV);
        vol_source += scalar_product(dH, gV);
      }
      if(include_stab)
      {
        vol_source += c1_dt * scalar_product(H, gV) + c0_dt2 * (J - static_cast<Number>(1.0));
      }

      int_p_out.submit_value(-vol_source, q);
      int_p_out.submit_gradient(transpose(H) * Ae, q);
    }

    int_p_out.integrate_scatter(p_int_flags, rhs_p);
  }

  // Boundary acceleration term -int_{Gamma_D} q_h (H N) . d^2 g_D / dt^2 dS.
  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();
  if(n_bfaces > 0)
  {
    FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, dim, Number> face_acc(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, 1, Number>   face_p_out(*matrix_free, true, dof_index_p, quad_index);

    for(unsigned int b = 0; b < n_bfaces; ++b)
    {
      unsigned int const               face  = n_inner + b;
      dealii::types::boundary_id const bid   = matrix_free->get_boundary_id(face);
      BoundaryType const               btype = boundary_descriptor->get_boundary_type(bid);

      if(btype == BoundaryType::Dirichlet or btype == BoundaryType::DirichletCached or
         btype == BoundaryType::DirichletNormal)
      {
        face_u.reinit(face);
        face_u.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
        face_p_out.reinit(face);

        auto const acc_it   = boundary_descriptor->dirichlet_bc_acceleration.find(bid);
        bool const has_func = (acc_it != boundary_descriptor->dirichlet_bc_acceleration.end() and
                               acc_it->second != nullptr);
        if(not has_func)
        {
          face_acc.reinit(face);
          face_acc.gather_evaluate(bdf_boundary_acc, dealii::EvaluationFlags::values);
        }

        for(unsigned int q = 0; q < n_q_points_face; ++q)
        {
          tensor const F_f = compute_F<dim, Number>(face_u.get_gradient(q));
          vector const h_N = compute_cofactor<dim, scalar>(F_f) * face_u.normal_vector(q);
          vector const ddg = has_func ?
                               FunctionEvaluator<1, dim, Number>::value(*(acc_it->second),
                                                                        face_u.quadrature_point(q),
                                                                        time) :
                               face_acc.get_value(q);
          face_p_out.submit_value(-(h_N * ddg), q);
        }

        face_p_out.integrate_scatter(dealii::EvaluationFlags::values, rhs_p);
      }
    }
  }

  rhs_p.compress(dealii::VectorOperation::add);

  // Shift inhomogeneous traction-boundary Dirichlet pressure data to RHS.
  ppe_operator.set_time(time);
  ppe_operator.rhs_add(rhs_p);
  ppe_operator.set_constrained_dofs_to_zero(rhs_p);

  if(is_pressure_singular())
    dealii::VectorTools::subtract_mean_value(rhs_p);

  ppe_operator.set_constrained_dofs_to_zero(p_np);
  if(is_pressure_singular())
    dealii::VectorTools::subtract_mean_value(p_np);

  ppe_linear_solver->update_preconditioner(update_prec);
  unsigned int const n_iter = ppe_linear_solver->solve(p_np, rhs_p);

  if(is_pressure_singular())
    dealii::VectorTools::subtract_mean_value(p_np);
  else
    ppe_operator.set_inhomogeneous_constrained_values(p_np);

  return n_iter;
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::compute_volume_error_norms(VectorType const & u,
                                                                     double &           l2_err,
                                                                     double & linf_err) const
{
  u.update_ghost_values();
  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);

  double local_l2_sq = 0.0;
  double local_linf  = 0.0;

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::gradients);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      tensor const F   = compute_F<dim, Number>(int_u.get_gradient(q));
      scalar const Jm1 = determinant(F) - static_cast<Number>(1.0);
      scalar const JxW = int_u.JxW(q);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        double const e = std::abs(static_cast<double>(Jm1[v]));
        local_l2_sq += e * e * static_cast<double>(JxW[v]);
        local_linf = std::max(local_linf, e);
      }
    }
  }

  l2_err   = std::sqrt(dealii::Utilities::MPI::sum(local_l2_sq, mpi_comm));
  linf_err = dealii::Utilities::MPI::max(local_linf, mpi_comm);
}

template<int dim, typename Number>
double
OperatorConsistentSplitting<dim, Number>::compute_velocity_divergence_l2_norm(
  VectorType const & u,
  VectorType const & v) const
{
  u.update_ghost_values();
  v.update_ghost_values();
  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_v(*matrix_free, dof_index_u_inhom, quad_index);

  double local_sq = 0.0;
  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::gradients);
    int_v.reinit(cell);
    int_v.gather_evaluate(v, dealii::EvaluationFlags::gradients);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      tensor const H = compute_cofactor<dim, scalar>(compute_F<dim, Number>(int_u.get_gradient(q)));
      scalar const divV = scalar_product(H, int_v.get_gradient(q));
      scalar const JxW  = int_u.JxW(q);
      for(unsigned int v_idx = 0; v_idx < n_lanes; ++v_idx)
      {
        double const d = static_cast<double>(divV[v_idx]);
        local_sq += d * d * static_cast<double>(JxW[v_idx]);
      }
    }
  }
  return std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm));
}

template<int dim, typename Number>
double
OperatorConsistentSplitting<dim, Number>::compute_displacement_l2_error(
  VectorType const &      u,
  dealii::Function<dim> & exact_u,
  double const            time) const
{
  u.update_ghost_values();
  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);

  double local_sq = 0.0;
  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::values);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      vector const diff =
        int_u.get_value(q) -
        FunctionEvaluator<1, dim, Number>::value(exact_u, int_u.quadrature_point(q), time);
      scalar const n2  = diff.norm_square();
      scalar const JxW = int_u.JxW(q);
      for(unsigned int v = 0; v < n_lanes; ++v)
        local_sq += static_cast<double>(n2[v]) * static_cast<double>(JxW[v]);
    }
  }
  return std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm));
}

template<int dim, typename Number>
double
OperatorConsistentSplitting<dim, Number>::compute_velocity_l2_error(VectorType const &      v_vec,
                                                                    dealii::Function<dim> & exact_v,
                                                                    double const time) const
{
  return compute_displacement_l2_error(v_vec, exact_v, time);
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::compute_pressure_errors(
  VectorType const &      p,
  dealii::Function<dim> & exact_p,
  double const            time,
  bool const              shift_mean_if_singular,
  double &                l2_error,
  double &                linfty_error,
  double &                boundary_linfty_error) const
{
  p.update_ghost_values();
  CellIntegrator<dim, 1, Number> int_p(*matrix_free, dof_index_p_inhom, quad_index);

  double shift = 0.0;
  if(shift_mean_if_singular and is_pressure_singular())
  {
    double local_num = 0.0;
    double local_ex  = 0.0;
    double local_vol = 0.0;
    for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
    {
      int_p.reinit(cell);
      int_p.gather_evaluate(p, dealii::EvaluationFlags::values);
      unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);
      for(unsigned int q = 0; q < n_q_points_cell; ++q)
      {
        scalar const pq = int_p.get_value(q);
        scalar const eq =
          FunctionEvaluator<0, dim, Number>::value(exact_p, int_p.quadrature_point(q), time);
        scalar const JxW = int_p.JxW(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          double const w = static_cast<double>(JxW[v]);
          local_num += static_cast<double>(pq[v]) * w;
          local_ex += static_cast<double>(eq[v]) * w;
          local_vol += w;
        }
      }
    }
    shift = (dealii::Utilities::MPI::sum(local_ex - local_num, mpi_comm)) /
            dealii::Utilities::MPI::sum(local_vol, mpi_comm);
  }

  double local_l2_sq     = 0.0;
  double local_linf      = 0.0;
  double local_bdry_linf = 0.0;

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_p.reinit(cell);
    int_p.gather_evaluate(p, dealii::EvaluationFlags::values);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      scalar const pq = int_p.get_value(q);
      scalar const eq =
        FunctionEvaluator<0, dim, Number>::value(exact_p, int_p.quadrature_point(q), time);
      scalar const JxW = int_p.JxW(q);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        double const dp =
          std::abs((static_cast<double>(pq[v]) + shift) - static_cast<double>(eq[v]));
        local_l2_sq += dp * dp * static_cast<double>(JxW[v]);
        local_linf = std::max(local_linf, dp);
      }
    }
  }

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();
  if(n_bfaces > 0)
  {
    FaceIntegrator<dim, 1, Number> face_p(*matrix_free, true, dof_index_p_inhom, quad_index);
    for(unsigned int b = 0; b < n_bfaces; ++b)
    {
      unsigned int const face = n_inner + b;
      face_p.reinit(face);
      face_p.gather_evaluate(p, dealii::EvaluationFlags::values);
      unsigned int const n_lanes = matrix_free->n_active_entries_per_face_batch(face);
      for(unsigned int q = 0; q < n_q_points_face; ++q)
      {
        scalar const pq = face_p.get_value(q);
        scalar const eq =
          FunctionEvaluator<0, dim, Number>::value(exact_p, face_p.quadrature_point(q), time);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          double const dp =
            std::abs((static_cast<double>(pq[v]) + shift) - static_cast<double>(eq[v]));
          local_bdry_linf = std::max(local_bdry_linf, dp);
        }
      }
    }
  }

  l2_error              = std::sqrt(dealii::Utilities::MPI::sum(local_l2_sq, mpi_comm));
  linfty_error          = dealii::Utilities::MPI::max(local_linf, mpi_comm);
  boundary_linfty_error = dealii::Utilities::MPI::max(local_bdry_linf, mpi_comm);
}

template class SplittingMomentumOperator<2, float>;
template class SplittingMomentumOperator<2, double>;
template class SplittingMomentumOperator<3, float>;
template class SplittingMomentumOperator<3, double>;

template class SplittingPressurePoissonOperator<2, float>;
template class SplittingPressurePoissonOperator<2, double>;
template class SplittingPressurePoissonOperator<3, float>;
template class SplittingPressurePoissonOperator<3, double>;

template class OperatorConsistentSplitting<2, float>;
template class OperatorConsistentSplitting<2, double>;
template class OperatorConsistentSplitting<3, float>;
template class OperatorConsistentSplitting<3, double>;

} // namespace Structure
} // namespace ExaDG
