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
OperatorConsistentSplitting<dim, Number>::OperatorConsistentSplitting(
  std::shared_ptr<Grid<dim> const>                grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>     mapping_in,
  std::shared_ptr<BoundaryDescriptor<dim> const>  boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>      field_functions_in,
  std::shared_ptr<MaterialDescriptor const>       material_descriptor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                mpi_comm_in,
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings_in)
  : grid(grid_in),
    mapping(mapping_in),
    multigrid_mappings(multigrid_mappings_in),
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
    quad_index_nodal_u(0),
    quad_index_nodal_p(0),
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
  if(multigrid_mappings == nullptr)
  {
    std::shared_ptr<dealii::Mapping<dim>> mapping_non_const =
      std::const_pointer_cast<dealii::Mapping<dim>>(mapping);
    multigrid_mappings =
      std::make_shared<MultigridMappings<dim, Number>>(mapping_non_const, mapping_non_const);
  }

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

  // Robin boundaries with a spring or (traced) dashpot get a weak impedance
  // condition in the PPE instead of the strong trace, if requested.
  pressure_dirichlet_ids = traction_boundary_ids;
  robin_weak_pressure_ids.clear();
  if(param.splitting_robin_pressure_impedance_factor > 0.0)
  {
    for(auto const & kv : boundary_descriptor->robin_bc)
    {
      double const c_eff =
        param.splitting_dashpot_in_pressure_trace ? kv.second.velocity_coefficient_c : 0.0;
      double const theta_k = param.splitting_robin_pressure_impedance_spring_factor < 0.0 ?
                               param.splitting_robin_pressure_impedance_factor :
                               param.splitting_robin_pressure_impedance_spring_factor;
      if(theta_k * kv.second.displacement_coefficient_k > 0.0 or c_eff > 0.0)
      {
        robin_weak_pressure_ids.insert(kv.first);
        pressure_dirichlet_ids.erase(kv.first);
      }
    }
  }
  has_pressure_dirichlet_boundary = has_traction_boundary and not pressure_dirichlet_ids.empty();

  // Pressure constraints: homogeneous Dirichlet on Gamma_N.
  affine_constraints_p_inhom.clear();
  add_hanging_node_and_periodicity_constraints(affine_constraints_p_inhom, *grid, dof_handler_p);
  affine_constraints_p.copy_from(affine_constraints_p_inhom);

  if(has_pressure_dirichlet_boundary)
  {
    std::map<dealii::types::boundary_id, dealii::ComponentMask> p_dir_map;
    fill_map_bid_to_mask_with_default_mask(p_dir_map, pressure_dirichlet_ids);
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
  if(param.splitting_stress_divergence_recovery != StressDivergenceRecovery::ProjectedC0)
    flags.cells |= dealii::update_hessians;
  if(param.splitting_stress_divergence_recovery == StressDivergenceRecovery::Distributional)
  {
    flags.inner_faces = dealii::update_values | dealii::update_gradients |
                        dealii::update_JxW_values | dealii::update_normal_vectors |
                        dealii::update_quadrature_points;
  }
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

  // Gauss-Lobatto points coincide with the support points of FE_Q and are
  // used for nodal interpolation between the displacement and pressure spaces.
  if(param.grid.element_type == ElementType::Hypercube)
  {
    unsigned int const deg_p = fe_p->degree;
    matrix_free_data->insert_quadrature(dealii::QGaussLobatto<dim>(param.degree + 1),
                                        "quad_nodal_u");
    matrix_free_data->insert_quadrature(dealii::QGaussLobatto<dim>(deg_p + 1), "quad_nodal_p");
  }

  dof_index_u       = matrix_free_data->get_dof_index("u_hom");
  dof_index_u_inhom = matrix_free_data->get_dof_index("u_inhom");
  dof_index_p       = matrix_free_data->get_dof_index("p_hom");
  dof_index_p_inhom = matrix_free_data->get_dof_index("p_inhom");
  quad_index        = matrix_free_data->get_quad_index("quad_split");
  if(param.grid.element_type == ElementType::Hypercube)
  {
    quad_index_nodal_u = matrix_free_data->get_quad_index("quad_nodal_u");
    quad_index_nodal_p = matrix_free_data->get_quad_index("quad_nodal_p");
  }

  matrix_free = std::make_shared<dealii::MatrixFree<dim, Number>>();
  matrix_free->reinit(*mapping,
                      matrix_free_data->get_dof_handler_vector(),
                      matrix_free_data->get_constraint_vector(),
                      matrix_free_data->get_quadrature_vector(),
                      matrix_free_data->data);

  n_q_points_cell = matrix_free->get_n_q_points(quad_index);
  n_q_points_face = matrix_free->get_n_q_points_face(quad_index);

  unsigned int const total_cell_q = matrix_free->n_cell_batches() * n_q_points_cell;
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
  is_robin_trace_dof.assign(projected_boundary_pressure.locally_owned_size(), 0);
  robin_alpha_face_q.resize_fast(matrix_free->n_boundary_face_batches() * n_q_points_face);
  for(unsigned int i = 0; i < robin_alpha_face_q.size(); ++i)
    robin_alpha_face_q[i] = dealii::make_vectorized_array<Number>(static_cast<Number>(0.0));

  if(has_pressure_dirichlet_boundary)
  {
    dealii::IndexSet const bset = dealii::DoFTools::extract_boundary_dofs(dof_handler_p,
                                                                          dealii::ComponentMask(),
                                                                          pressure_dirichlet_ids);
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
      row_sum, ones, *matrix_free, dof_index_p_inhom, quad_index, pressure_dirichlet_ids);

    matrix_free->initialize_dof_vector(boundary_mass_p_inv_diag, dof_index_p_inhom);
    for(unsigned int i = 0; i < boundary_mass_p_inv_diag.locally_owned_size(); ++i)
    {
      Number const val = std::abs(row_sum.local_element(i));
      if(is_traction_boundary_dof[i] != 0 and val > static_cast<Number>(1.e-12))
        boundary_mass_p_inv_diag.local_element(i) = static_cast<Number>(1.0) / val;
      else
        boundary_mass_p_inv_diag.local_element(i) = static_cast<Number>(1.0);
    }

    std::set<dealii::types::boundary_id> robin_trace_ids;
    for(auto const & kv : boundary_descriptor->robin_bc)
      if(pressure_dirichlet_ids.count(kv.first) > 0)
        robin_trace_ids.insert(kv.first);
    if(not robin_trace_ids.empty())
    {
      dealii::IndexSet const rset = dealii::DoFTools::extract_boundary_dofs(
        dof_handler_p, dealii::ComponentMask(), robin_trace_ids);
      for(auto const global_idx : rset)
      {
        if(part->in_local_range(global_idx))
          is_robin_trace_dof[part->global_to_local(global_idx)] = 1;
      }
    }
  }

  setup_preconditioners();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::setup_preconditioners()
{
  SplittingOperatorData<dim> split_data;
  split_data.bc                          = boundary_descriptor;
  split_data.material_descriptor         = material_descriptor;
  split_data.cofactor_treatment          = param.splitting_cofactor_treatment;
  split_data.augmented_lagrangian_factor = param.splitting_augmented_lagrangian_factor;
  split_data.grad_div_parameter          = param.splitting_grad_div_parameter;
  split_data.density                     = param.density;
  split_data.pull_back_traction          = param.pull_back_traction;
  split_data.quad_index                  = quad_index;

  // Momentum operator, preconditioner, and Newton solver.
  SplittingOperatorData<dim> mom_data = split_data;
  mom_data.dof_index                  = dof_index_u;
  mom_data.dof_index_inhomogeneous    = dof_index_u_inhom;
  mom_data.dof_index_coefficients     = dof_index_u_inhom;
  mom_data.operator_is_singular       = false;
  momentum_operator.initialize(*matrix_free, affine_constraints_u, mom_data);

  if(param.splitting_pressure_increment_correction > 0.0)
  {
    correction_operator.initialize(*matrix_free, affine_constraints_u, mom_data);
    correction_operator.set_mass_and_support_only(true);
    correction_preconditioner =
      std::make_shared<JacobiPreconditioner<SplittingMomentumOperator<dim, Number>>>(
        correction_operator, false);
  }

  matrix_free->initialize_dof_vector(momentum_linearization, dof_index_u);
  matrix_free->initialize_dof_vector(p_star_carrier, dof_index_u);

  if(param.preconditioner == Preconditioner::None)
  {
    momentum_preconditioner = std::make_shared<IdentityPreconditioner<Number>>();
  }
  else if(param.preconditioner == Preconditioner::PointJacobi)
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
  else if(param.preconditioner == Preconditioner::Multigrid)
  {
    AssertThrow(param.grid.element_type == ElementType::Hypercube,
                dealii::ExcMessage("Multigrid for the consistent splitting scheme requires "
                                   "hypercube elements."));

    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> dirichlet_bc =
      boundary_descriptor->dirichlet_bc;
    for(auto const bid : boundary_descriptor->dirichlet_cached_bc)
      dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

    momentum_multigrid = std::make_shared<SplittingMomentumMultigrid<dim, Number>>(mpi_comm);
    momentum_multigrid->initialize(param.multigrid_data,
                                   grid,
                                   multigrid_mappings,
                                   *fe_u,
                                   momentum_operator,
                                   dirichlet_bc,
                                   boundary_descriptor->dirichlet_bc_component_mask,
                                   boundary_descriptor->dirichlet_normal_bc);
    momentum_multigrid->set_coefficient_vectors(&momentum_linearization,
                                                &momentum_linearization,
                                                &p_star_carrier);
    momentum_preconditioner = momentum_multigrid;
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
  SplittingOperatorData<dim> ppe_data = split_data;
  ppe_data.dof_index                  = dof_index_p;
  ppe_data.dof_index_inhomogeneous    = dof_index_p_inhom;
  ppe_data.dof_index_coefficients     = dof_index_p_inhom;
  ppe_data.operator_is_singular       = not has_traction_boundary;
  ppe_operator.initialize(*matrix_free, affine_constraints_p, ppe_data);
  ppe_operator.set_boundary_pressure(&projected_boundary_pressure, &is_traction_boundary_dof);
  ppe_operator.set_robin_boundary(robin_weak_pressure_ids, &robin_alpha_face_q);

  if(param.pressure_preconditioner == Preconditioner::None)
  {
    ppe_preconditioner = std::make_shared<IdentityPreconditioner<Number>>();
  }
  else if(param.pressure_preconditioner == Preconditioner::PointJacobi)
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
        ppe_operator, false, param.pressure_multigrid_data.coarse_problem.amg_data);
  }
  else if(param.pressure_preconditioner == Preconditioner::Multigrid)
  {
    AssertThrow(param.grid.element_type == ElementType::Hypercube,
                dealii::ExcMessage("Multigrid for the consistent splitting scheme requires "
                                   "hypercube elements."));

    AssertThrow(robin_weak_pressure_ids.empty(),
                dealii::ExcMessage("The Robin pressure impedance condition is not yet "
                                   "available on the multigrid levels."));
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> dirichlet_bc;
    for(auto const bid : pressure_dirichlet_ids)
      dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1));

    for(unsigned int d = 0; d < dim; ++d)
      matrix_free->initialize_dof_vector(displacement_in_pressure_space[d], dof_index_p);

    pressure_multigrid = std::make_shared<SplittingPressureMultigrid<dim, Number>>(mpi_comm);
    pressure_multigrid->initialize(param.pressure_multigrid_data,
                                   grid,
                                   multigrid_mappings,
                                   *fe_p,
                                   ppe_operator,
                                   not has_traction_boundary,
                                   dirichlet_bc);
    pressure_multigrid->set_coefficient_vectors(&displacement_in_pressure_space);
    ppe_preconditioner = pressure_multigrid;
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
OperatorConsistentSplitting<dim, Number>::interpolate_pressure_into_displacement_space(
  VectorType &       dst,
  VectorType const & p) const
{
  p.update_ghost_values();

  CellIntegrator<dim, 1, Number>   int_p(*matrix_free, dof_index_p_inhom, quad_index_nodal_u);
  CellIntegrator<dim, dim, Number> int_c(*matrix_free, dof_index_u_inhom, quad_index_nodal_u);

  unsigned int const n_nodes = int_c.dofs_per_component;
  AssertThrow(n_nodes == int_p.n_q_points,
              dealii::ExcMessage("Nodal quadrature does not match the displacement space."));

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_p.reinit(cell);
    int_p.gather_evaluate(p, dealii::EvaluationFlags::values);
    int_c.reinit(cell);
    for(unsigned int i = 0; i < n_nodes; ++i)
    {
      int_c.begin_dof_values()[i] = int_p.get_value(i);
      for(unsigned int d = 1; d < dim; ++d)
        int_c.begin_dof_values()[d * n_nodes + i] = static_cast<Number>(0.0);
    }
    int_c.set_dof_values_plain(dst);
  }
  dst.zero_out_ghost_values();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::interpolate_displacement_into_pressure_space(
  std::array<VectorType, dim> & dst,
  VectorType const &            u) const
{
  u.update_ghost_values();

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index_nodal_p);
  CellIntegrator<dim, 1, Number>   int_s(*matrix_free, dof_index_p_inhom, quad_index_nodal_p);

  unsigned int const n_nodes = int_s.dofs_per_component;
  AssertThrow(n_nodes == int_u.n_q_points,
              dealii::ExcMessage("Nodal quadrature does not match the pressure space."));

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::values);
    int_s.reinit(cell);
    for(unsigned int d = 0; d < dim; ++d)
    {
      for(unsigned int i = 0; i < n_nodes; ++i)
        int_s.begin_dof_values()[i] = int_u.get_value(i)[d];
      int_s.set_dof_values_plain(dst[d]);
    }
  }
  for(unsigned int d = 0; d < dim; ++d)
    dst[d].zero_out_ghost_values();
}

template<int dim, typename Number>
void
OperatorConsistentSplitting<dim, Number>::initialize_material_coefficients()
{
  mu_cell_q.resize(matrix_free->n_cell_batches() * n_q_points_cell);
  grad_mu_cell_q.resize(matrix_free->n_cell_batches() * n_q_points_cell);
  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u, quad_index);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      auto const Xq     = int_u.quadrature_point(q);
      scalar     mu_vec = dealii::make_vectorized_array<Number>(0.0);
      vector     grad_mu_vec;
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

          // Central differences, since user functions need not implement
          // Function::gradient().
          has_variable_shear_modulus = true;
          for(unsigned int d = 0; d < dim; ++d)
          {
            double const       step = 1.e-6 * (1.0 + std::abs(pt[d]));
            dealii::Point<dim> pp = pt, pm = pt;
            pp[d] += step;
            pm[d] -= step;
            grad_mu_vec[d][v] = static_cast<Number>(
              (nh_data->shear_modulus_function->value(pp) -
               nh_data->shear_modulus_function->value(pm)) /
              (2.0 * step));
          }
        }
        else
        {
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus);
        }
      }
      if(n_lanes > 0)
      {
        for(unsigned int v = n_lanes; v < scalar::size(); ++v)
        {
          mu_vec[v] = mu_vec[0];
          for(unsigned int d = 0; d < dim; ++d)
            grad_mu_vec[d][v] = grad_mu_vec[d][0];
        }
      }
      mu_cell_q[cell * n_q_points_cell + q]      = mu_vec;
      grad_mu_cell_q[cell * n_q_points_cell + q] = grad_mu_vec;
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

  if(param.splitting_stress_divergence_recovery == StressDivergenceRecovery::Distributional)
  {
    mu_iface_m_q.resize(n_inner * n_q_points_face);
    mu_iface_p_q.resize(n_inner * n_q_points_face);

    FaceIntegrator<dim, dim, Number> face_m(*matrix_free, true, dof_index_u, quad_index);
    FaceIntegrator<dim, dim, Number> face_p(*matrix_free, false, dof_index_u, quad_index);
    for(unsigned int face = 0; face < n_inner; ++face)
    {
      face_m.reinit(face);
      face_p.reinit(face);
      unsigned int const n_lanes = matrix_free->n_active_entries_per_face_batch(face);

      for(unsigned int q = 0; q < n_q_points_face; ++q)
      {
        auto const Xq_m = face_m.quadrature_point(q);
        auto const Xq_p = face_p.quadrature_point(q);
        scalar     mu_m = dealii::make_vectorized_array<Number>(0.0);
        scalar     mu_p = dealii::make_vectorized_array<Number>(0.0);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          auto const [cell_m, fn_m] = matrix_free->get_face_iterator(face, v, true, dof_index_u);
          auto const [cell_p, fn_p] = matrix_free->get_face_iterator(face, v, false, dof_index_u);
          (void)fn_m;
          (void)fn_p;
          auto const nh_m = std::static_pointer_cast<IncompressibleNeoHookeanData<dim>>(
            material_descriptor->find(cell_m->material_id())->second);
          auto const nh_p = std::static_pointer_cast<IncompressibleNeoHookeanData<dim>>(
            material_descriptor->find(cell_p->material_id())->second);
          if(nh_m->shear_modulus_function != nullptr)
          {
            dealii::Point<dim> pt;
            for(unsigned int d = 0; d < dim; ++d)
              pt[d] = Xq_m[d][v];
            mu_m[v] = static_cast<Number>(nh_m->shear_modulus_function->value(pt));
          }
          else
          {
            mu_m[v] = static_cast<Number>(nh_m->shear_modulus);
          }

          if(nh_p->shear_modulus_function != nullptr)
          {
            dealii::Point<dim> pt;
            for(unsigned int d = 0; d < dim; ++d)
              pt[d] = Xq_p[d][v];
            mu_p[v] = static_cast<Number>(nh_p->shear_modulus_function->value(pt));
          }
          else
          {
            mu_p[v] = static_cast<Number>(nh_p->shear_modulus);
          }
        }
        if(n_lanes > 0)
        {
          for(unsigned int v = n_lanes; v < scalar::size(); ++v)
          {
            mu_m[v] = mu_m[0];
            mu_p[v] = mu_p[0];
          }
        }
        mu_iface_m_q[face * n_q_points_face + q] = mu_m;
        mu_iface_p_q[face * n_q_points_face + q] = mu_p;
      }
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
  momentum_linearization.copy_locally_owned_data_from(u_lin);
  momentum_linearization.update_ghost_values();

  momentum_operator.set_linearization(momentum_linearization, *active_u_star, active_u_hist_vel);
}

template<int dim, typename Number>
typename OperatorConsistentSplitting<dim, Number>::vector
OperatorConsistentSplitting<dim, Number>::compute_reference_traction(
  FaceIntegrator<dim, dim, Number> const & integrator,
  unsigned int const                       q,
  BoundaryType const                       boundary_type,
  dealii::types::boundary_id const         boundary_id,
  tensor const &                           F,
  vector const &                           u,
  vector const &                           v,
  double const                             time,
  bool const                               include_dashpot) const
{
  vector traction = calculate_neumann_value<dim, Number>(
    q, integrator, boundary_type, boundary_id, boundary_descriptor, time);

  if(param.pull_back_traction)
  {
    tensor const H = compute_cofactor<dim, scalar>(F);
    if(boundary_type == BoundaryType::RobinSpringDashpotPressure)
      traction = H * traction; // -p N -> -p H N
    else
      traction *= (H * integrator.normal_vector(q)).norm();
  }

  auto const it = boundary_descriptor->robin_bc.find(boundary_id);
  if(it != boundary_descriptor->robin_bc.end() and
     (boundary_type == BoundaryType::NeumannCached or
      boundary_type == BoundaryType::RobinSpringDashpotPressure))
  {
    RobinParameters const & robin = it->second;
    Number const            k     = static_cast<Number>(robin.displacement_coefficient_k);
    Number const            c     = static_cast<Number>(robin.velocity_coefficient_c);
    vector const            N     = integrator.normal_vector(q);

    if(robin.displacement_normal_projection)
      traction -= N * (k * (N * u));
    else
      traction -= k * u;

    if(include_dashpot)
    {
      if(robin.velocity_normal_projection)
        traction -= N * (c * (N * v));
      else
        traction -= c * v;
    }
  }

  return traction;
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
    FaceIntegrator<dim, dim, Number> face_uhist(*matrix_free, true, dof_index_u_inhom, quad_index);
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
        face_u_in.reinit(face);
        face_u_in.gather_evaluate(u_eval,
                                  dealii::EvaluationFlags::values |
                                    dealii::EvaluationFlags::gradients);
        face_uhist.reinit(face);
        face_uhist.gather_evaluate(*active_u_hist_vel, dealii::EvaluationFlags::values);

        for(unsigned int q = 0; q < n_q_points_face; ++q)
        {
          vector const u_q = face_u_in.get_value(q);
          vector const v_q = g0_dt * u_q + face_uhist.get_value(q);
          tensor const F_q = compute_F<dim, Number>(face_u_in.get_gradient(q));

          vector const tr = compute_reference_traction(
            face_u_out, q, btype, bid, F_q, u_q, v_q, active_time, true /* include_dashpot */);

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
  momentum_operator.set_time(time);
  momentum_operator.set_pressure(p_star, dof_index_p_inhom, 0 /* component */);

  if(momentum_multigrid != nullptr)
  {
    interpolate_pressure_into_displacement_space(p_star_carrier, p_star);
    momentum_multigrid->set_coefficient_vectors(&momentum_linearization,
                                                active_u_star,
                                                &p_star_carrier);
  }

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
OperatorConsistentSplitting<dim, Number>::apply_pressure_increment_correction(
  VectorType &       u_np,
  VectorType const & p_np,
  VectorType const & p_used,
  double const       gamma0,
  double const       dt,
  double const       time)
{
  double const theta = param.splitting_pressure_increment_correction;
  if(theta <= 0.0)
    return;

  VectorType dp(p_np);
  dp.add(static_cast<Number>(-1.0), p_used);
  dp.update_ghost_values();
  u_np.update_ghost_values();

  VectorType rhs, du;
  matrix_free->initialize_dof_vector(rhs, dof_index_u);
  matrix_free->initialize_dof_vector(du, dof_index_u);

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, 1, Number>   int_dp(*matrix_free, dof_index_p_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_out(*matrix_free, dof_index_u, quad_index);
  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
    int_dp.reinit(cell);
    int_dp.gather_evaluate(dp, dealii::EvaluationFlags::values);
    int_out.reinit(cell);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      tensor const H = compute_cofactor<dim, scalar>(compute_F<dim, Number>(int_u.get_gradient(q)));
      int_out.submit_gradient(int_dp.get_value(q) * H, q);
    }
    int_out.integrate_scatter(dealii::EvaluationFlags::gradients, rhs);
  }
  rhs.compress(dealii::VectorOperation::add);
  correction_operator.set_constrained_dofs_to_zero(rhs);

  double const vel_fac  = gamma0 / dt;
  double       mass_fac = param.density * vel_fac * vel_fac;
  if(param.weak_damping_active)
    mass_fac += param.density * param.weak_damping_coefficient * vel_fac;
  correction_operator.set_step_factors(mass_fac, vel_fac);
  correction_operator.set_time(time);
  correction_preconditioner->update();

  double const rhs_norm = rhs.l2_norm();
  if(rhs_norm > 0.0)
  {
    dealii::SolverControl        sc(1000, std::max(1.e-14, 1.e-12 * rhs_norm));
    dealii::SolverCG<VectorType> cg(sc);
    cg.solve(correction_operator, du, rhs, *correction_preconditioner);
  }
  u_np.zero_out_ghost_values();
  u_np.add(static_cast<Number>(theta), du);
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
  VectorType const & v_np,
  double const       time)
{
  projected_boundary_pressure = static_cast<Number>(0.0);
  if(not has_pressure_dirichlet_boundary)
    return;

  u_np.update_ghost_values();

  VectorType brhs;
  matrix_free->initialize_dof_vector(brhs, dof_index_p_inhom);

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();

  FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u_inhom, quad_index);
  FaceIntegrator<dim, dim, Number> face_v(*matrix_free, true, dof_index_u_inhom, quad_index);
  FaceIntegrator<dim, 1, Number>   face_p(*matrix_free, true, dof_index_p_inhom, quad_index);

  v_np.update_ghost_values();

  for(unsigned int b = 0; b < n_bfaces; ++b)
  {
    unsigned int const               face = n_inner + b;
    dealii::types::boundary_id const bid  = matrix_free->get_boundary_id(face);
    if(pressure_dirichlet_ids.find(bid) == pressure_dirichlet_ids.end())
      continue;

    BoundaryType const btype = boundary_descriptor->get_boundary_type(bid);

    face_u.reinit(face);
    face_u.gather_evaluate(u_np,
                           dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
    face_v.reinit(face);
    face_v.gather_evaluate(v_np, dealii::EvaluationFlags::values);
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

      // The dashpot acts implicitly in the momentum step. By default it is
      // left out here: the trace then misses the normal dashpot traction,
      // which vanishes in the static limit, while including it couples the
      // boundary pressure to the end-of-step velocity, which is unstable for
      // large dashpot coefficients relative to the mesh size.
      vector const t0 = compute_reference_traction(face_u,
                                                   q,
                                                   btype,
                                                   bid,
                                                   F,
                                                   face_u.get_value(q),
                                                   face_v.get_value(q),
                                                   time,
                                                   param.splitting_dashpot_in_pressure_trace);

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
                                                         pressure_dirichlet_ids,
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
                                                              double const       leray_factor,
                                                              double const volume_penalty_factor,
                                                              bool const   update_prec)
{
  u_np.update_ghost_values();
  v_np.update_ghost_values();
  bdf_boundary_acc.update_ghost_values();

  // 1. Update configuration and (for ProjectedC0) C^0-projected stress rows.
  bool const use_proj =
    (param.splitting_stress_divergence_recovery == StressDivergenceRecovery::ProjectedC0);
  if(use_proj)
    recover_projected_elastic_stress(u_np);
  ppe_operator.set_configuration(u_np, dof_index_u_inhom);
  if(pressure_multigrid != nullptr)
    interpolate_displacement_into_pressure_space(displacement_in_pressure_space, u_np);

  // Pressure of the momentum step, for the impedance condition.
  VectorType p_used_robin;
  if(not robin_weak_pressure_ids.empty())
  {
    p_used_robin = p_np;
    p_used_robin.update_ghost_values();
  }

  // 2. Project consistent traction-boundary pressure trace onto Gamma_N.
  compute_traction_boundary_pressure(u_np, v_np, time);

  // Optional relaxation of the strong trace on Robin boundaries towards the
  // pressure p_used of the momentum step (p_np on entry).
  double const theta_relax = param.splitting_robin_trace_relaxation;
  if(theta_relax != 1.0 and has_pressure_dirichlet_boundary)
  {
    Number const th = static_cast<Number>(theta_relax);
    for(unsigned int i = 0; i < projected_boundary_pressure.locally_owned_size(); ++i)
    {
      if(is_robin_trace_dof[i] != 0)
      {
        Number const p_used = p_np.local_element(i);
        projected_boundary_pressure.local_element(i) =
          p_used + th * (projected_boundary_pressure.local_element(i) - p_used);
      }
    }
    projected_boundary_pressure.update_ghost_values();
  }

  // 3. Assemble matrix-free weak PPE right-hand side.
  VectorType rhs_p;
  initialize_dof_vector_pressure(rhs_p);
  rhs_p = static_cast<Number>(0.0);

  Number const inv_rho0  = static_cast<Number>(1.0 / param.density);
  Number const damp_rate = param.weak_damping_active ?
                             static_cast<Number>(param.weak_damping_coefficient) :
                             static_cast<Number>(0.0);
  Number const c1_fac    = static_cast<Number>(leray_factor);
  Number const c1_dt     = static_cast<Number>(leray_factor / dt);
  Number const c0_dt2    = static_cast<Number>(volume_penalty_factor / (dt * dt));

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_v(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, dim, Number> int_acc(*matrix_free, dof_index_u_inhom, quad_index);
  std::array<std::unique_ptr<CellIntegrator<dim, dim, Number>>, dim> int_pi;
  if(use_proj)
  {
    for(unsigned int a = 0; a < dim; ++a)
    {
      int_pi[a] = std::make_unique<CellIntegrator<dim, dim, Number>>(*matrix_free,
                                                                     dof_index_u_inhom,
                                                                     quad_index);
    }
  }
  CellIntegrator<dim, 1, Number> int_p_out(*matrix_free, dof_index_p, quad_index);

  auto const p_int_flags = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  auto const u_eval_flags =
    use_proj ? dealii::EvaluationFlags::gradients :
               (dealii::EvaluationFlags::gradients | dealii::EvaluationFlags::hessians);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_np, u_eval_flags);

    int_v.reinit(cell);
    int_v.gather_evaluate(v_np,
                          dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);

    if(param.splitting_leray_use_bdf_history)
    {
      int_acc.reinit(cell);
      int_acc.gather_evaluate(bdf_boundary_acc, dealii::EvaluationFlags::gradients);
    }

    if(use_proj)
    {
      for(unsigned int a = 0; a < dim; ++a)
      {
        int_pi[a]->reinit(cell);
        int_pi[a]->gather_evaluate(projected_stress_rows[a], dealii::EvaluationFlags::gradients);
      }
    }

    int_p_out.reinit(cell);

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;
      tensor const       F   = compute_F<dim, Number>(int_u.get_gradient(q));
      scalar const       J   = determinant(F);
      if(not use_proj)
        H_ppe_q[idx] = compute_cofactor<dim, scalar>(F);
      tensor const & H   = H_ppe_q[idx];
      tensor const   gV  = int_v.get_gradient(q);
      vector const   V_q = int_v.get_value(q);

      vector div_Pe;
      if(use_proj)
      {
        for(unsigned int a = 0; a < dim; ++a)
          div_Pe[a] = int_pi[a]->get_divergence(q);
      }
      else
      {
        // Div(mu F) = mu Laplace(u) + F Grad(mu).
        div_Pe = mu_cell_q[idx] * int_u.get_laplacian(q);
        if(has_variable_shear_modulus)
          div_Pe += F * grad_mu_cell_q[idx];
      }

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
      if(param.splitting_leray_use_bdf_history)
        vol_source += c1_fac * scalar_product(H, int_acc.get_gradient(q));
      else
        vol_source += c1_dt * scalar_product(H, gV);
      vol_source += c0_dt2 * (J - static_cast<Number>(1.0));

      int_p_out.submit_value(-vol_source, q);
      int_p_out.submit_gradient(transpose(H) * Ae, q);
    }

    int_p_out.integrate_scatter(p_int_flags, rhs_p);
  }

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();

  // Interior-face traction jump term for distributional stress divergence.
  if(param.splitting_stress_divergence_recovery == StressDivergenceRecovery::Distributional and
     n_inner > 0)
  {
    FaceIntegrator<dim, dim, Number> face_u_m(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, dim, Number> face_u_p(*matrix_free, false, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, 1, Number>   face_p_m(*matrix_free, true, dof_index_p, quad_index);
    FaceIntegrator<dim, 1, Number>   face_p_p(*matrix_free, false, dof_index_p, quad_index);
    Number const                     half_inv_rho = static_cast<Number>(-0.5) * inv_rho0;

    for(unsigned int face = 0; face < n_inner; ++face)
    {
      face_u_m.reinit(face);
      face_u_p.reinit(face);
      face_u_m.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
      face_u_p.gather_evaluate(u_np, dealii::EvaluationFlags::gradients);
      face_p_m.reinit(face);
      face_p_p.reinit(face);

      for(unsigned int q = 0; q < n_q_points_face; ++q)
      {
        unsigned int const fidx      = face * n_q_points_face + q;
        tensor const       F_m       = compute_F<dim, Number>(face_u_m.get_gradient(q));
        tensor const       F_p       = compute_F<dim, Number>(face_u_p.get_gradient(q));
        tensor const       H_m       = compute_cofactor<dim, scalar>(F_m);
        tensor const       H_p       = compute_cofactor<dim, scalar>(F_p);
        vector const       N_m       = face_u_m.normal_vector(q);
        vector const       jump_Pe_N = (mu_iface_m_q[fidx] * F_m - mu_iface_p_q[fidx] * F_p) * N_m;

        face_p_m.submit_gradient(half_inv_rho * (transpose(H_m) * jump_Pe_N), q);
        face_p_p.submit_gradient(half_inv_rho * (transpose(H_p) * jump_Pe_N), q);
      }

      face_p_m.integrate_scatter(dealii::EvaluationFlags::gradients, rhs_p);
      face_p_p.integrate_scatter(dealii::EvaluationFlags::gradients, rhs_p);
    }
  }

  // Boundary acceleration term -int_{Gamma_D} q_h (H N) . d^2 g_D / dt^2 dS.
  if(n_bfaces > 0)
  {
    FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, dim, Number> face_v(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, dim, Number> face_acc(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, 1, Number>   face_p_out(*matrix_free, true, dof_index_p, quad_index);
    FaceIntegrator<dim, 1, Number>   face_pstar(*matrix_free, true, dof_index_p_inhom, quad_index);
    std::array<std::unique_ptr<FaceIntegrator<dim, dim, Number>>, dim> face_pi;
    for(unsigned int a = 0; a < dim; ++a)
      face_pi[a] = std::make_unique<FaceIntegrator<dim, dim, Number>>(*matrix_free,
                                                                     true,
                                                                     dof_index_u_inhom,
                                                                     quad_index);

    for(unsigned int b = 0; b < n_bfaces; ++b)
    {
      unsigned int const               face  = n_inner + b;
      dealii::types::boundary_id const bid   = matrix_free->get_boundary_id(face);
      BoundaryType const               btype = boundary_descriptor->get_boundary_type(bid);

      if(robin_weak_pressure_ids.count(bid) > 0)
      {
        // Impedance condition p + beta N.K Grad(p - p^*) = g in increment
        // form, imposed weakly through the natural boundary term
        //   (q, N.(K Grad p - H^T A_e))
        //   = (q, alpha (g - p) + N.K Grad p^* - h.A_e),  alpha = 1/beta,
        // with p^* the pressure of the momentum step (p_np on entry). The
        // term alpha (p, q) is part of the PPE operator.
        AssertThrow(use_proj,
                    dealii::ExcMessage("The Robin pressure impedance condition requires "
                                       "ProjectedC0 stress recovery."));
        RobinParameters const & robin = boundary_descriptor->robin_bc.find(bid)->second;
        double const            c_eff =
          param.splitting_dashpot_in_pressure_trace ? robin.velocity_coefficient_c : 0.0;
        double const g0      = active_gamma0;
        double const theta_c = param.splitting_robin_pressure_impedance_factor;
        double const theta_k = param.splitting_robin_pressure_impedance_spring_factor < 0.0 ?
                                 theta_c :
                                 param.splitting_robin_pressure_impedance_spring_factor;
        double const beta_s  = theta_c * c_eff * dt / g0 +
                              theta_k * robin.displacement_coefficient_k * dt * dt / (g0 * g0);
        double const theta_cap = param.splitting_robin_pressure_impedance_cap;

        face_u.reinit(face);
        face_u.gather_evaluate(u_np,
                               dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
        face_v.reinit(face);
        face_v.gather_evaluate(v_np, dealii::EvaluationFlags::values);
        face_pstar.reinit(face);
        face_pstar.gather_evaluate(p_used_robin, dealii::EvaluationFlags::gradients);
        for(unsigned int a = 0; a < dim; ++a)
        {
          face_pi[a]->reinit(face);
          face_pi[a]->gather_evaluate(projected_stress_rows[a], dealii::EvaluationFlags::gradients);
        }
        face_p_out.reinit(face);

        for(unsigned int q = 0; q < n_q_points_face; ++q)
        {
          tensor const F  = compute_F<dim, Number>(face_u.get_gradient(q));
          tensor const H  = compute_cofactor<dim, scalar>(F);
          vector const N  = face_u.normal_vector(q);
          vector const h  = H * N;
          scalar const h2 = std::max(dealii::make_vectorized_array<Number>(
                                       static_cast<Number>(1.e-12)),
                                     h.norm_square());
          scalar const mu = mu_bface_q[b * n_q_points_face + q];

          vector const t0 = compute_reference_traction(face_u,
                                                       q,
                                                       btype,
                                                       bid,
                                                       F,
                                                       face_u.get_value(q),
                                                       face_v.get_value(q),
                                                       time,
                                                       param.splitting_dashpot_in_pressure_trace);
          scalar const g  = param.splitting_isochoric_traction_bc ?
                              (mu - t0 * h) / h2 :
                              ((mu * (F * N) - t0) * h) / h2;

          scalar beta = dealii::make_vectorized_array<Number>(static_cast<Number>(beta_s));
          if(theta_cap > 0.0)
            beta = std::min(beta,
                            static_cast<Number>(theta_cap * dt) *
                              std::sqrt(static_cast<Number>(param.density) * mu));
          scalar const alpha = h2 / beta;
          robin_alpha_face_q[b * n_q_points_face + q] = alpha;

          vector div_Pe;
          for(unsigned int a = 0; a < dim; ++a)
            div_Pe[a] = face_pi[a]->get_divergence(q);
          vector f_body;
          if(param.body_force and field_functions->right_hand_side != nullptr)
          {
            f_body = FunctionEvaluator<1, dim, Number>::value(*(field_functions->right_hand_side),
                                                              face_u.quadrature_point(q),
                                                              time);
            if(param.pull_back_body_force)
              f_body *= determinant(F);
          }
          vector const Ae = inv_rho0 * (div_Pe + f_body) - damp_rate * face_v.get_value(q);
          scalar const nKgp_star = inv_rho0 * (h * (H * face_pstar.get_gradient(q)));

          face_p_out.submit_value(alpha * g + nKgp_star - h * Ae, q);
        }

        face_p_out.integrate_scatter(dealii::EvaluationFlags::values, rhs_p);
      }
      else if(btype == BoundaryType::Dirichlet or btype == BoundaryType::DirichletCached or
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
std::pair<double, double>
OperatorConsistentSplitting<dim, Number>::compute_robin_pressure_load_change(
  VectorType const & u,
  VectorType const & dp) const
{
  u.update_ghost_values();
  dp.update_ghost_values();

  double local_sq = 0.0, local_area = 0.0;

  unsigned int const n_inner  = matrix_free->n_inner_face_batches();
  unsigned int const n_bfaces = matrix_free->n_boundary_face_batches();
  if(n_bfaces > 0)
  {
    FaceIntegrator<dim, dim, Number> face_u(*matrix_free, true, dof_index_u_inhom, quad_index);
    FaceIntegrator<dim, 1, Number>   face_p(*matrix_free, true, dof_index_p_inhom, quad_index);

    for(unsigned int b = 0; b < n_bfaces; ++b)
    {
      unsigned int const               face = n_inner + b;
      dealii::types::boundary_id const bid  = matrix_free->get_boundary_id(face);
      if(boundary_descriptor->get_boundary_type(bid) != BoundaryType::RobinSpringDashpotPressure)
        continue;

      face_u.reinit(face);
      face_u.gather_evaluate(u, dealii::EvaluationFlags::gradients);
      face_p.reinit(face);
      face_p.gather_evaluate(dp, dealii::EvaluationFlags::values);
      unsigned int const n_lanes = matrix_free->n_active_entries_per_face_batch(face);

      for(unsigned int q = 0; q < n_q_points_face; ++q)
      {
        tensor const H   = compute_cofactor<dim, scalar>(compute_F<dim, Number>(face_u.get_gradient(q)));
        vector const HN  = H * face_u.normal_vector(q);
        scalar const dp2 = face_p.get_value(q) * face_p.get_value(q) * (HN * HN);
        scalar const JxW = face_u.JxW(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          local_sq += static_cast<double>(dp2[v]) * static_cast<double>(JxW[v]);
          local_area += static_cast<double>(JxW[v]);
        }
      }
    }
  }

  return {std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm)),
          dealii::Utilities::MPI::sum(local_area, mpi_comm)};
}

template<int dim, typename Number>
double
OperatorConsistentSplitting<dim, Number>::compute_projected_volume_defect(VectorType const & u) const
{
  u.update_ghost_values();

  VectorType b, m;
  initialize_dof_vector_pressure(b);
  initialize_dof_vector_pressure(m);
  b = static_cast<Number>(0.0);
  m = static_cast<Number>(0.0);

  CellIntegrator<dim, dim, Number> int_u(*matrix_free, dof_index_u_inhom, quad_index);
  CellIntegrator<dim, 1, Number>   int_b(*matrix_free, dof_index_p, quad_index);
  CellIntegrator<dim, 1, Number>   int_m(*matrix_free, dof_index_p, quad_index);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::gradients);
    int_b.reinit(cell);
    int_m.reinit(cell);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      scalar const J = determinant(compute_F<dim, Number>(int_u.get_gradient(q)));
      int_b.submit_value(J - static_cast<Number>(1.0), q);
      int_m.submit_value(dealii::make_vectorized_array<Number>(1.0), q);
    }
    int_b.integrate_scatter(dealii::EvaluationFlags::values, b);
    int_m.integrate_scatter(dealii::EvaluationFlags::values, m);
  }
  b.compress(dealii::VectorOperation::add);
  m.compress(dealii::VectorOperation::add);

  double local_sq = 0.0;
  for(unsigned int i = 0; i < b.locally_owned_size(); ++i)
  {
    double const mi = static_cast<double>(m.local_element(i));
    if(mi > 0.0)
    {
      double const bi = static_cast<double>(b.local_element(i));
      local_sq += bi * bi / mi;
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

template class OperatorConsistentSplitting<2, float>;
template class OperatorConsistentSplitting<2, double>;
template class OperatorConsistentSplitting<3, float>;
template class OperatorConsistentSplitting<3, double>;

} // namespace Structure
} // namespace ExaDG
