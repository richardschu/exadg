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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_VARIABLE_VISCOSITY_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_VARIABLE_VISCOSITY_APPLICATION_H_

// C/C++
#include <array>
#include <cmath>
#include <iomanip>
#include <random>
#include <vector>

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>

namespace ExaDG
{
namespace IncNS
{
enum class VarViscMeshType
{
  Cartesian,
  Deformed,
  Curved,
  FittedSpheres
};

enum class ViscosityProfile
{
  PlanarJump,
  Checkerboard,
  SingleSinker,
  MultiSinker,
  RandomSinkers
};

enum class ForcingType
{
  Buoyancy,
  LidDriven
};

/*
 * Indicator chi(x) in [0, 1] for high-viscosity regions in [0, 1]^dim.
 *   - PlanarJump   (SolCx):        x_0 >= 0.5
 *   - Checkerboard (corner jump):  parity of (x_i >= 0.5) across all axes
 *   - SingleSinker (1 sphere):     |x - (0.5,...,0.5)| <= 0.20
 *   - MultiSinker  (8 spheres):    8 enclosed spheres inside [0, 1]^3
 * When transition_width > 0, replaces sharp jumps by smooth tanh transitions.
 */
template<int dim>
inline std::vector<std::pair<dealii::Point<dim>, double>>
get_sinker_spheres(ViscosityProfile const profile, bool const fitted_grid)
{
  std::vector<std::pair<dealii::Point<dim>, double>> spheres;
  if(profile == ViscosityProfile::SingleSinker)
  {
    dealii::Point<dim> c;
    for(unsigned int d = 0; d < dim; ++d)
      c[d] = 0.5;
    spheres.emplace_back(c, fitted_grid ? 0.25 : 0.20);
  }
  else if(profile == ViscosityProfile::MultiSinker)
  {
    if(fitted_grid)
    {
      // 2^dim interface-fitted spheres tiled on a 2x2(x2) grid of sub-cubes of [0, 1]^dim.
      double const radius = 0.125;
      if(dim == 2)
      {
        for(unsigned int ix = 0; ix < 2; ++ix)
          for(unsigned int iy = 0; iy < 2; ++iy)
          {
            dealii::Point<dim> c;
            c[0] = 0.25 + 0.5 * ix;
            c[1] = 0.25 + 0.5 * iy;
            spheres.emplace_back(c, radius);
          }
      }
      else
      {
        for(unsigned int ix = 0; ix < 2; ++ix)
          for(unsigned int iy = 0; iy < 2; ++iy)
            for(unsigned int iz = 0; iz < 2; ++iz)
            {
              dealii::Point<dim> c;
              c[0] = 0.25 + 0.5 * ix;
              c[1] = 0.25 + 0.5 * iy;
              c[2] = 0.25 + 0.5 * iz;
              spheres.emplace_back(c, radius);
            }
      }
    }
    else
    {
      // 8 deterministic non-overlapping enclosed spheres inside [0, 1]^3
      // (or 4 enclosed circles inside [0, 1]^2 when dim == 2).
      static constexpr std::array<std::array<double, 4>, 8> raw = {{{{0.24, 0.26, 0.25, 0.12}},
                                                                    {{0.74, 0.24, 0.28, 0.11}},
                                                                    {{0.27, 0.75, 0.24, 0.13}},
                                                                    {{0.76, 0.73, 0.26, 0.10}},
                                                                    {{0.25, 0.23, 0.76, 0.11}},
                                                                    {{0.73, 0.27, 0.74, 0.12}},
                                                                    {{0.26, 0.74, 0.75, 0.10}},
                                                                    {{0.75, 0.76, 0.73, 0.13}}}};

      unsigned int const n_spheres = (dim == 2) ? 4u : 8u;
      for(unsigned int s = 0; s < n_spheres; ++s)
      {
        dealii::Point<dim> c;
        for(unsigned int d = 0; d < dim; ++d)
          c[d] = raw[s][d];
        spheres.emplace_back(c, raw[s][3]);
      }
    }
  }
  return spheres;
}

/*
 * Indicator 1 - chi(x) of the multi-sinker benchmark of Rudi, Stadler,
 * Ghattas (SIAM J. Sci. Comput. 39, 2017), chi = prod_i (1 - exp(-delta
 * max(0, |x - c_i| - omega / 2)^2)), with delta = 200, omega = 0.1, and
 * n_sinkers centers drawn with a fixed seed. The centers are moved downward
 * by @p shift, periodically in [0, 1).
 */
template<int dim>
inline double
evaluate_random_sinkers_indicator(dealii::Point<dim> const & p,
                                  unsigned int const         n_sinkers,
                                  double const               shift = 0.0)
{
  std::mt19937                           generator(1);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);

  double const delta = 200.0, omega = 0.1;
  double       chi = 1.0;
  for(unsigned int s = 0; s < n_sinkers; ++s)
  {
    dealii::Point<dim> c;
    for(unsigned int d = 0; d < dim; ++d)
      c[d] = distribution(generator);
    c[dim - 1] -= shift;
    c[dim - 1] -= std::floor(c[dim - 1]);
    double const dist = std::max(0.0, p.distance(c) - 0.5 * omega);
    chi *= 1.0 - std::exp(-delta * dist * dist);
  }
  return 1.0 - chi;
}

template<int dim>
inline double
evaluate_viscosity_indicator(dealii::Point<dim> const & p,
                             ViscosityProfile const     profile,
                             double const               transition_width,
                             bool const                 fitted_grid = false,
                             unsigned int const         n_sinkers   = 0,
                             double const               shift       = 0.0)
{
  if(profile == ViscosityProfile::RandomSinkers)
    return evaluate_random_sinkers_indicator(p, n_sinkers, shift);

  auto step_fn = [&](double const signed_dist) -> double {
    if(transition_width > 0.0)
      return 0.5 * (1.0 + std::tanh(signed_dist / transition_width));
    else
      return (signed_dist >= 0.0) ? 1.0 : 0.0;
  };

  if(profile == ViscosityProfile::PlanarJump)
  {
    return step_fn(p[0] - 0.5);
  }
  else if(profile == ViscosityProfile::Checkerboard)
  {
    if(transition_width > 0.0)
    {
      double prod = 1.0;
      for(unsigned int d = 0; d < dim; ++d)
        prod *= std::tanh((p[d] - 0.5) / transition_width);
      return 0.5 * (1.0 + prod);
    }
    else
    {
      unsigned int parity = 0;
      for(unsigned int d = 0; d < dim; ++d)
        if(p[d] >= 0.5)
          parity ^= 1u;
      return (parity == 1u) ? 1.0 : 0.0;
    }
  }
  else if(profile == ViscosityProfile::SingleSinker or profile == ViscosityProfile::MultiSinker)
  {
    auto const spheres = get_sinker_spheres<dim>(profile, fitted_grid);
    double     chi     = 0.0;
    for(auto const & [center, radius] : spheres)
    {
      double const r = p.distance(center);
      chi            = std::max(chi, step_fn(radius - r));
    }
    return chi;
  }

  AssertThrow(false, dealii::ExcNotImplemented());
  return 0.0;
}

template<int dim>
class PrescribedViscosityFunction : public dealii::Function<dim>
{
public:
  PrescribedViscosityFunction(ViscosityProfile const profile_in,
                              double const           viscosity_min_in,
                              double const           viscosity_contrast_in,
                              double const           transition_width_in,
                              bool const             fitted_grid_in     = false,
                              unsigned int const     n_sinkers_in       = 0,
                              double const           sinker_velocity_in = 0.0)
    : dealii::Function<dim>(1, 0.0),
      profile(profile_in),
      viscosity_min(viscosity_min_in),
      viscosity_contrast(viscosity_contrast_in),
      transition_width(transition_width_in),
      fitted_grid(fitted_grid_in),
      n_sinkers(n_sinkers_in),
      sinker_velocity(sinker_velocity_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const final
  {
    double const chi = evaluate_viscosity_indicator(
      p, profile, transition_width, fitted_grid, n_sinkers, sinker_velocity * this->get_time());
    // linear blending as in Rudi et al. (2017)
    if(profile == ViscosityProfile::RandomSinkers)
      return viscosity_min * (1.0 + (viscosity_contrast - 1.0) * chi);
    if(transition_width > 0.0)
      return viscosity_min * std::pow(viscosity_contrast, chi);
    else
      return (chi > 0.5) ? (viscosity_min * viscosity_contrast) : viscosity_min;
  }

private:
  ViscosityProfile const profile;
  double const           viscosity_min;
  double const           viscosity_contrast;
  double const           transition_width;
  bool const             fitted_grid;
  unsigned int const     n_sinkers;
  double const           sinker_velocity;
};

template<int dim>
class BuoyancyBodyForce : public dealii::Function<dim>
{
public:
  BuoyancyBodyForce(ViscosityProfile const profile_in,
                    double const           transition_width_in,
                    bool const             fitted_grid_in     = false,
                    unsigned int const     n_sinkers_in       = 0,
                    double const           sinker_velocity_in = 0.0)
    : dealii::Function<dim>(dim, 0.0),
      profile(profile_in),
      transition_width(transition_width_in),
      fitted_grid(fitted_grid_in),
      n_sinkers(n_sinkers_in),
      sinker_velocity(sinker_velocity_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(component != dim - 1)
      return 0.0;

    if(profile == ViscosityProfile::SingleSinker or profile == ViscosityProfile::MultiSinker or
       profile == ViscosityProfile::RandomSinkers)
    {
      // Dense high-viscosity sinkers pull downward under gravity.
      return -evaluate_viscosity_indicator(
        p, profile, transition_width, fitted_grid, n_sinkers, sinker_velocity * this->get_time());
    }
    else
    {
      // Classic SolCx-style smooth buoyancy forcing in vertical direction.
      double prod = 1.0;
      for(unsigned int d = 0; d < dim; ++d)
        prod *= std::sin(dealii::numbers::PI * p[d]);
      return -prod;
    }
  }

private:
  ViscosityProfile const profile;
  double const           transition_width;
  bool const             fitted_grid;
  unsigned int const     n_sinkers;
  double const           sinker_velocity;
};

template<int dim>
class LidVelocityBC : public dealii::Function<dim>
{
public:
  LidVelocityBC() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(component == 0 and std::abs(p[dim - 1] - 1.0) < 1.e-12)
    {
      double val = 16.0 * p[0] * (1.0 - p[0]);
      if(dim == 3)
        val *= 4.0 * p[1] * (1.0 - p[1]);
      else
        val *= 0.25;
      return val;
    }
    return 0.0;
  }
};

template<int dim, typename Number>
class PostProcessorVarVisc : public PostProcessor<dim, Number>
{
public:
  typedef PostProcessor<dim, Number> Base;
  typedef typename Base::VectorType  VectorType;
  typedef typename Base::Operator    Operator;

  PostProcessorVarVisc(PostProcessorData<dim> const &               postprocessor_data,
                       MPI_Comm const &                             mpi_comm_in,
                       bool const                                   print_norms_in,
                       unsigned int const                           num_visc_updates_in,
                       std::shared_ptr<FieldFunctions<dim>> const & field_functions_in,
                       double const                                 viscosity_min_in,
                       double const                                 viscosity_contrast_in,
                       double const                                 time_step_size_in = 0.0)
    : Base(postprocessor_data, mpi_comm_in),
      print_norms(print_norms_in),
      num_visc_updates(num_visc_updates_in),
      field_functions(field_functions_in),
      viscosity_min(viscosity_min_in),
      viscosity_contrast(viscosity_contrast_in),
      time_step_size(time_step_size_in),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_in) == 0)
  {
  }

  void
  setup(Operator const & pde_operator, bool const restarted_simulation) override
  {
    Base::setup(pde_operator, restarted_simulation);
    op_ptr = &pde_operator;
  }

  void
  do_postprocessing(VectorType const &     velocity,
                    VectorType const &     pressure,
                    double const           time             = 0.0,
                    types::time_step const time_step_number = numbers::steady_timestep) override
  {
    Base::do_postprocessing(velocity, pressure, time, time_step_number);

    // moving sinkers: the viscosity is evaluated at the time of the next time
    // step before its solve
    if(time_step_size > 0.0 and field_functions != nullptr and
       field_functions->viscosity != nullptr)
      field_functions->viscosity->set_time(time + time_step_size);

    if(op_ptr == nullptr)
      return;

    if(num_visc_updates > 0 and not visc_bench_done and velocity.l2_norm() > 0.0)
    {
      visc_bench_done = true;
      auto * coupled_op =
        dynamic_cast<OperatorCoupled<dim, Number> *>(const_cast<Operator *>(op_ptr));
      if(coupled_op != nullptr and field_functions != nullptr)
      {
        MPI_Barrier(this->mpi_comm);
        dealii::Timer timer;
        for(unsigned int k = 0; k < num_visc_updates; ++k)
        {
          double const scale = 1.0 + 0.5 * double(k + 1);
          if(not field_functions->material_viscosities.empty())
            field_functions->material_viscosities[1] = viscosity_min * viscosity_contrast * scale;
          coupled_op->refresh_viscosity_and_preconditioner(velocity, time + double(k + 1));
        }
        MPI_Barrier(this->mpi_comm);
        double const t_all = dealii::Utilities::MPI::max(timer.wall_time(), this->mpi_comm);
        pcout << std::endl
              << "Prescribed viscosity update benchmark (" << num_visc_updates
              << " updates):" << std::endl
              << "  Total refresh time (s): " << std::scientific << std::setprecision(6) << t_all
              << std::endl
              << "  Mean per update (s):    " << (t_all / double(num_visc_updates)) << std::endl;
      }
    }

    if(not print_norms)
      return;

    auto const & dof_u   = op_ptr->get_dof_handler_u();
    auto const & dof_p   = op_ptr->get_dof_handler_p();
    auto const & mapping = op_ptr->get_mapping();
    auto const & fe_u    = dof_u.get_fe();
    auto const & fe_p    = dof_p.get_fe();

    VectorType u_gh, p_gh;
    u_gh.reinit(velocity);
    u_gh.copy_locally_owned_data_from(velocity);
    u_gh.update_ghost_values();
    p_gh.reinit(pressure);
    p_gh.copy_locally_owned_data_from(pressure);
    p_gh.update_ghost_values();

    dealii::Quadrature<dim> quad =
      fe_u.reference_cell().is_simplex() ?
        dealii::Quadrature<dim>(dealii::QGaussSimplex<dim>(fe_u.degree + 1)) :
        dealii::Quadrature<dim>(dealii::QGauss<dim>(fe_u.degree + 1));

    dealii::FEValues<dim> fe_val_u(*mapping,
                                   fe_u,
                                   quad,
                                   dealii::update_values | dealii::update_gradients |
                                     dealii::update_JxW_values);
    dealii::FEValues<dim> fe_val_p(*mapping,
                                   fe_p,
                                   quad,
                                   dealii::update_values | dealii::update_JxW_values);

    dealii::FEValuesExtractors::Vector const vel_ex(0);
    std::vector<dealii::Tensor<1, dim>>      val_u(quad.size());
    std::vector<dealii::Tensor<2, dim>>      grad_u(quad.size());
    std::vector<Number>                      val_p(quad.size());

    double u_sq = 0.0, div_sq = 0.0, p_sq = 0.0;
    auto   cell_p = dof_p.begin_active();
    for(auto const & cell_u : dof_u.active_cell_iterators())
    {
      if(cell_u->is_locally_owned())
      {
        fe_val_u.reinit(cell_u);
        fe_val_p.reinit(cell_p);
        fe_val_u[vel_ex].get_function_values(u_gh, val_u);
        fe_val_u[vel_ex].get_function_gradients(u_gh, grad_u);
        fe_val_p.get_function_values(p_gh, val_p);
        for(unsigned int q = 0; q < quad.size(); ++q)
        {
          double const d = dealii::trace(grad_u[q]);
          u_sq += (val_u[q] * val_u[q]) * fe_val_u.JxW(q);
          div_sq += d * d * fe_val_u.JxW(q);
          p_sq += double(val_p[q]) * double(val_p[q]) * fe_val_p.JxW(q);
        }
      }
      ++cell_p;
    }

    VectorType disc_div;
    op_ptr->initialize_vector_pressure(disc_div);
    op_ptr->evaluate_velocity_divergence_term(disc_div, velocity, time);

    pcout << std::endl
          << "Solution diagnostics:" << std::endl
          << "  Velocity ||u||_L2:      " << std::scientific << std::setprecision(8)
          << std::sqrt(dealii::Utilities::MPI::sum(u_sq, this->mpi_comm)) << std::endl
          << "  Pressure ||p||_L2:      "
          << std::sqrt(dealii::Utilities::MPI::sum(p_sq, this->mpi_comm)) << std::endl
          << "  Broken ||div u||_L2:    "
          << std::sqrt(dealii::Utilities::MPI::sum(div_sq, this->mpi_comm)) << std::endl
          << "  Discrete ||B u - b||_2: " << disc_div.l2_norm() << std::endl;
  }

private:
  bool const                           print_norms;
  unsigned int const                   num_visc_updates;
  bool                                 visc_bench_done = false;
  std::shared_ptr<FieldFunctions<dim>> field_functions;
  double const                         viscosity_min;
  double const                         viscosity_contrast;
  double const                         time_step_size;
  dealii::ConditionalOStream           pcout;
  Operator const *                     op_ptr = nullptr;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    patch_data.solver         = VertexPatchSolver::Woodbury;
    patch_data.preconditioner = VertexPatchSolverPreconditioner::BlockJacobi;
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("EquationType", equation_type, "Stokes or NavierStokes.");
      prm.add_parameter("FormulationViscousTerm",
                        formulation_viscous_term,
                        "DivergenceFormulation (physical stress) or LaplaceFormulation.");
      prm.add_parameter(
        "ViscosityProfile",
        viscosity_profile,
        "PlanarJump (SolCx), Checkerboard, SingleSinker, MultiSinker, or RandomSinkers.");
      prm.add_parameter("NumberOfSinkers",
                        n_random_sinkers,
                        "Number of sinkers of the RandomSinkers profile.");
      prm.add_parameter("ViscosityMin", viscosity_min, "Minimum (background) kinematic viscosity.");
      prm.add_parameter("ViscosityContrast",
                        viscosity_contrast,
                        "Viscosity ratio nu_max / nu_min (>= 1).");
      prm.add_parameter("ViscosityTransitionWidth",
                        viscosity_transition_width,
                        "Smooth tanh transition width (0 = sharp discontinuous jump).");
      prm.add_parameter("ForcingType",
                        forcing_type,
                        "Buoyancy (no-slip box with gravity) or LidDriven (smooth lid).");
      prm.add_parameter("ElementType",
                        element_type,
                        "Element type of the grid (Hypercube or Simplex).");
      prm.add_parameter("SpatialDiscretization",
                        spatial_discretization,
                        "Velocity space: L2 (DG) or HDIV (Raviart-Thomas or BDM).");
      prm.add_parameter("SimplexSubdivisions",
                        simplex_subdivisions,
                        "Base cube subdivisions per axis for ElementType = Simplex.");
      prm.add_parameter("MeshType",
                        mesh_type,
                        "Mesh geometry: Cartesian, Deformed (MappingQ1), or Curved (MappingQ).");
      prm.add_parameter("MeshDeformation",
                        mesh_deformation,
                        "Interior deformation amplitude for Deformed and Curved meshes.");
      prm.add_parameter("UseDivergencePenalty",
                        use_divergence_penalty,
                        "Include ExaDG divergence penalty term.");
      prm.add_parameter("UseContinuityPenalty",
                        use_continuity_penalty,
                        "Include ExaDG continuity penalty term.");
      prm.add_parameter("PenaltyTermsInVelocityPreconditioner",
                        penalty_terms_in_velocity_preconditioner,
                        "Include divergence and continuity penalty terms in velocity multigrid.");
      prm.add_parameter("GradDivCoefficient",
                        grad_div_coefficient,
                        "Coefficient of the grad-div term (augmented Lagrangian), 0: off.");
      prm.add_parameter("GradDivFormulation",
                        grad_div_formulation,
                        "Formulation of the grad-div term (GradDivCoefficient > 0).");
      prm.add_parameter(
        "GradDivWeighting",
        grad_div_weighting,
        "Grad-div weighting: Constant or Viscosity (gamma * B^T M_p(1/nu)^{-1} B).");
      prm.add_parameter("GradDivTransferCorrection",
                        grad_div_transfer_correction,
                        "Optional divergence correction of phMG intergrid transfers.");
      prm.add_parameter("GradDivTransferCorrectionIterations",
                        grad_div_transfer_correction_iterations,
                        "Smoother iterations used in GradDivTransferCorrection.",
                        dealii::Patterns::Integer(0, 20),
                        false);
      prm.add_parameter("LinearSolverAbsoluteTolerance",
                        linear_solver_abs_tol,
                        "Absolute tolerance of the linear solver of the coupled system.");
      prm.add_parameter("LinearSolverRelativeTolerance",
                        linear_solver_rel_tol,
                        "Relative tolerance of the linear solver of the coupled system.");
      prm.add_parameter("LinearSolverMaxIterations",
                        linear_solver_max_iter,
                        "Maximum iterations of the outer Krylov solver.");
      prm.add_parameter("PreconditionerPressureBlock",
                        preconditioner_pressure_block,
                        "Schur complement preconditioner of the coupled solver.");
      prm.add_parameter("IterativeSolveOfVelocityBlock",
                        iterative_solve_of_velocity_block,
                        "Solve the velocity block of the block preconditioner iteratively.");
      prm.add_parameter("MultigridTypeVelocityBlock",
                        multigrid_type_velocity_block,
                        "Multigrid type of the velocity block.");
      prm.add_parameter("MultigridPSequenceVelocityBlock",
                        multigrid_p_sequence_velocity_block,
                        "p-sequence of the velocity-block multigrid.");
      prm.add_parameter("MultigridCoarseDegreeVelocityBlock",
                        multigrid_coarse_degree_velocity_block,
                        "Minimum (coarse) polynomial degree of the velocity-block p-multigrid.");
      prm.add_parameter("MultigridCoarseSolverVelocityBlock",
                        multigrid_coarse_solver_velocity_block,
                        "Coarse-grid solver of the velocity-block multigrid.");
      prm.add_parameter("MultigridCoarseDirectSolverVelocityBlock",
                        multigrid_coarse_direct_solver_velocity_block,
                        "Direct solver backend for MultigridCoarseSolverVelocityBlock = Direct.");
      prm.add_parameter("MultigridCoarsePreconditionerVelocityBlock",
                        multigrid_coarse_preconditioner_velocity_block,
                        "Coarse-grid preconditioner for iterative coarse velocity solver.");
      prm.add_parameter("MultigridCoarseSolverMaxIter",
                        multigrid_coarse_solver_max_iter,
                        "Max iterations for iterative coarse velocity solver (0 = default).",
                        dealii::Patterns::Integer(0));
      prm.add_parameter("MultigridCoarseSolverRelTol",
                        multigrid_coarse_solver_rel_tol,
                        "Relative tolerance for iterative coarse velocity solver (< 0 = default).",
                        dealii::Patterns::Double(-1.0, 1.0));
      prm.add_parameter("SmootherVelocityBlock",
                        smoother_velocity_block,
                        "Multigrid smoother of the velocity block.");
      prm.add_parameter("SmootherPreconditionerVelocityBlock",
                        smoother_preconditioner_velocity_block,
                        "Preconditioner of the multigrid smoother of the velocity block.");
      prm.add_parameter("SmootherIterations",
                        smoother_iterations_velocity_block,
                        "Multigrid smoother iterations of the velocity block.");
      prm.add_parameter("SmootherRelaxationFactor",
                        smoother_relaxation_factor_velocity_block,
                        "Relaxation factor of the Jacobi smoother of the velocity block.");
      prm.add_parameter("VertexPatchCombination",
                        patch_data.combination,
                        "Combination of the vertex patch solutions.");
      prm.add_parameter("VertexPatchOrdering",
                        patch_data.ordering,
                        "Order of the vertex patches (not for VertexPatchCombination = Additive).");
      prm.add_parameter("PatchSolver", patch_data.solver, "Solver of the vertex patch problems.");
      prm.add_parameter("PatchLUPrecision",
                        patch_data.lu_precision,
                        "Number type of the LU factorizations (PatchSolver = Direct).");
      prm.add_parameter("PatchWoodburyInnerIterations",
                        patch_data.woodbury_inner_iterations,
                        "Inner local patch GMRES iterations (0 = single Woodbury apply).");
      prm.add_parameter("WoodburyCompressTraces",
                        patch_data.woodbury_compress_traces,
                        "Compress exterior pressure-cell traces in Woodbury patches.");
      prm.add_parameter("WoodburyShareCellFactors",
                        patch_data.woodbury_share_cell_factors,
                        "Share cell-diagonal LU factors across overlapping Woodbury patches.");
      prm.add_parameter("WoodburyCacheUnweightedTraces",
                        patch_data.woodbury_cache_unweighted_traces,
                        "Cache unweighted pressure-trace bases across viscosity updates.");
      prm.add_parameter("NumPrescribedViscosityUpdates",
                        num_visc_updates,
                        "Benchmark N prescribed viscosity preconditioner refreshes after solve.",
                        dealii::Patterns::Integer(0, 100));
      prm.add_parameter("PatchPreconditioner",
                        patch_data.preconditioner,
                        "Preconditioner of the iterative vertex patch solver.");
      prm.add_parameter("PatchMaxIterations",
                        patch_data.solver_data.max_iter,
                        "Maximum iterations of the iterative vertex patch solver.");
      prm.add_parameter("PatchRelativeTolerance",
                        patch_data.solver_data.rel_tol,
                        "Relative tolerance of the iterative vertex patch solver.");
      prm.add_parameter("PatchPrintTimings",
                        patch_data.print_timings,
                        "Print Woodbury/Schwarz timing breakdown.");
      prm.add_parameter("SinkerVelocity",
                        sinker_velocity,
                        "Downward velocity of the random sinkers; > 0: unsteady Stokes problem.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("EndTime", end_time, "End time (SinkerVelocity > 0).");
      prm.add_parameter("TimeStepSize", time_step_size, "Time step size (SinkerVelocity > 0).");
      prm.add_parameter("UpdatePreconditionerEveryTimeSteps",
                        update_prec_ts,
                        "Update the coupled preconditioner every N time steps.",
                        dealii::Patterns::Integer(1, 100000));
      prm.add_parameter("UpdatePreconditionerIterationGrowthFactor",
                        update_prec_iteration_growth_factor,
                        "Rebuild the coupled preconditioner if the iterations exceed this factor "
                        "times the iterations after the last rebuild (0: off).",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("UpdatePreconditionerCostFactor",
                        update_prec_cost_factor,
                        "Rebuild the coupled preconditioner if the accumulated time of the "
                        "excess iterations exceeds this factor times the rebuild time (0: off).",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("PrintPreconditionerUpdates",
                        print_preconditioner_updates,
                        "Print every preconditioner rebuild and its trigger.");
      prm.add_parameter("PrintSolutionNorms",
                        print_solution_norms,
                        "Print L2 velocity/pressure/divergence norms.");
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type             = unsteady() ? ProblemType::Unsteady : ProblemType::Steady;
    this->param.equation_type            = equation_type;
    this->param.formulation_viscous_term = formulation_viscous_term;
    this->param.formulation_convective_term = FormulationConvectiveTerm::DivergenceFormulation;
    this->param.right_hand_side             = (forcing_type == ForcingType::Buoyancy);

    // PHYSICAL QUANTITIES
    this->param.start_time           = 0.0;
    this->param.end_time             = unsteady() ? end_time : 1.0;
    this->param.viscosity            = viscosity_min;
    this->param.prescribed_viscosity = true;

    // COUPLED DISCRETIZATION, steady or BDF2 for moving sinkers
    this->param.solver_type             = unsteady() ? SolverType::Unsteady : SolverType::Steady;
    this->param.temporal_discretization = TemporalDiscretization::BDFCoupledSolution;
    this->param.treatment_of_convective_term    = TreatmentOfConvectiveTerm::Implicit;
    this->param.treatment_of_variable_viscosity = TreatmentOfVariableViscosity::Explicit;
    this->param.calculation_of_time_step_size   = TimeStepCalculation::UserSpecified;
    this->param.time_step_size                  = unsteady() ? time_step_size : 1.0;
    if(unsteady())
    {
      this->param.order_time_integrator                = 2;
      this->param.start_with_low_order                 = true;
      this->param.solver_info_data.interval_time_steps = 1;
    }
    this->param.quad_rule_linearization = QuadratureRuleLinearization::Standard;

    // SPATIAL DISCRETIZATION
    this->param.grid.element_type      = element_type;
    this->param.spatial_discretization = spatial_discretization;
    if(element_type == ElementType::Simplex)
    {
      this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
      this->param.grid.create_coarse_triangulations = true;
      this->param.mapping_degree =
        (mesh_type == VarViscMeshType::Curved or mesh_type == VarViscMeshType::FittedSpheres) ?
          std::min(this->param.degree_u, 3u) :
          1;
      this->param.mapping_degree_coarse_grids                     = 1;
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }
    else
    {
      this->param.grid.triangulation_type = TriangulationType::Distributed;
      if((grad_div_formulation == GradDivFormulation::AugmentationExactPreconditioner or
          spatial_discretization == SpatialDiscretization::HDIV) and
         (multigrid_type_velocity_block == MultigridType::phMG or
          multigrid_type_velocity_block == MultigridType::hMG))
        this->param.grid.create_coarse_triangulations = true;
      this->param.mapping_degree =
        (mesh_type == VarViscMeshType::Deformed) ? 1 : this->param.degree_u;
      this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
      // Variable viscosity requires cell-wise inverse mass blocks on pressure.
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }
    this->param.degree_p = DegreePressure::MixedOrder;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // penalty terms
    this->param.use_divergence_penalty                     = use_divergence_penalty;
    this->param.use_continuity_penalty                     = use_continuity_penalty;
    this->param.apply_penalty_terms_in_postprocessing_step = false;
    this->param.type_penalty_parameter = (equation_type == EquationType::Stokes) ?
                                           TypePenaltyParameter::ViscousTerm :
                                           TypePenaltyParameter::ConvectiveTerm;
    this->param.include_penalty_terms_in_velocity_preconditioner =
      penalty_terms_in_velocity_preconditioner;

    // pure Dirichlet BCs -> fix zero mean pressure
    this->param.adjust_pressure_level = AdjustPressureLevel::ApplyZeroMeanValue;

    // COUPLED SOLVER
    this->param.use_scaling_continuity     = false;
    this->param.newton_solver_data_coupled = Newton::SolverData(100, 1.e-12, 1.e-8);
    this->param.solver_data_coupled        = SolverData(linear_solver_max_iter,
                                                 linear_solver_abs_tol,
                                                 linear_solver_rel_tol,
                                                 LinearSolver::FGMRES,
                                                 std::min(linear_solver_max_iter, 1000u));

    this->param.solver_data_coupled.preconditioner_update.iteration_growth_factor =
      update_prec_iteration_growth_factor;
    this->param.solver_data_coupled.preconditioner_update.cost_factor = update_prec_cost_factor;
    this->param.solver_data_coupled.preconditioner_update.print = print_preconditioner_updates;
    this->param.solver_data_coupled.preconditioner_update.label = "coupled";

    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;
    this->param.update_preconditioner_coupled_every_time_steps = update_prec_ts;

    // velocity block preconditioner
    this->param.preconditioner_velocity_block = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block =
      (equation_type == EquationType::Stokes) ? MultigridOperatorType::ReactionDiffusion :
                                                MultigridOperatorType::ReactionConvectionDiffusion;
    this->param.multigrid_data_velocity_block.type       = multigrid_type_velocity_block;
    this->param.multigrid_data_velocity_block.p_sequence = multigrid_p_sequence_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_degree =
      multigrid_coarse_degree_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.smoother = smoother_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
      smoother_preconditioner_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.iterations =
      smoother_iterations_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor =
      smoother_relaxation_factor_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.vertex_patch = patch_data;
    this->param.multigrid_data_velocity_block.coarse_problem.solver =
      multigrid_coarse_solver_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_problem.direct_solver =
      multigrid_coarse_direct_solver_velocity_block;
    if(multigrid_coarse_preconditioner_velocity_block != MultigridCoarseGridPreconditioner::None)
      this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
        multigrid_coarse_preconditioner_velocity_block;
    if(multigrid_coarse_solver_max_iter > 0)
    {
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.max_iter =
        multigrid_coarse_solver_max_iter;
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.max_krylov_size =
        std::min(multigrid_coarse_solver_max_iter, 100u);
    }
    if(multigrid_coarse_solver_rel_tol >= 0.0)
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.rel_tol =
        multigrid_coarse_solver_rel_tol;

    this->param.iterative_solve_of_velocity_block = iterative_solve_of_velocity_block;

    // Schur-complement preconditioner
    this->param.preconditioner_pressure_block = preconditioner_pressure_block;

    // grad-div augmented Lagrangian parameters
    this->param.grad_div_coefficient                    = grad_div_coefficient;
    this->param.grad_div_penalty_factor                 = 1.0;
    this->param.grad_div_formulation                    = grad_div_formulation;
    this->param.grad_div_weighting                      = grad_div_weighting;
    this->param.grad_div_transfer_correction            = grad_div_transfer_correction;
    this->param.grad_div_transfer_correction_iterations = grad_div_transfer_correction_iterations;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const spheres = (mesh_type == VarViscMeshType::FittedSpheres) ?
                           get_sinker_spheres<dim>(viscosity_profile, true /*fitted_grid*/) :
                           std::vector<std::pair<dealii::Point<dim>, double>>();

    auto attach_sphere_manifolds = [&](dealii::Triangulation<dim> & tria) {
      for(unsigned int s = 0; s < spheres.size(); ++s)
        tria.set_manifold(static_cast<dealii::types::manifold_id>(1 + s),
                          dealii::SphericalManifold<dim>(spheres[s].first));
    };

    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        double const       left = 0.0, right = 1.0;
        unsigned int const frequency = 2;

        if(mesh_type == VarViscMeshType::FittedSpheres)
        {
          AssertThrow(
            viscosity_profile == ViscosityProfile::SingleSinker or
              viscosity_profile == ViscosityProfile::MultiSinker,
            dealii::ExcMessage(
              "VarViscMeshType::FittedSpheres requires SingleSinker or MultiSinker profile."));

          // Build one or 2^dim interface-fitted sphere-in-cube unit cells using
          // GridGenerator::hyper_ball + GridGenerator::hyper_cube_with_spherical_hole,
          // merge them conformally, attach SphericalManifold on each spherical
          // interface, and (for ElementType::Simplex) convert to tetrahedra.
          double const outer_half =
            (viscosity_profile == ViscosityProfile::SingleSinker) ? 0.5 : 0.25;

          std::vector<dealii::Triangulation<dim>>         blocks(spheres.size());
          std::vector<dealii::Triangulation<dim> const *> block_ptrs;
          block_ptrs.reserve(spheres.size());

          for(unsigned int s = 0; s < spheres.size(); ++s)
          {
            dealii::Point<dim> const & center = spheres[s].first;
            double const               radius = spheres[s].second;

            dealii::Triangulation<dim> inner_ball, outer_cube;
            dealii::GridGenerator::hyper_ball(inner_ball, dealii::Point<dim>(), radius, false);
            dealii::GridGenerator::hyper_cube_with_spherical_hole(outer_cube,
                                                                  radius,
                                                                  outer_half,
                                                                  false);
            inner_ball.reset_all_manifolds();
            outer_cube.reset_all_manifolds();

            for(auto const & cell : inner_ball.active_cell_iterators())
              cell->set_material_id(1);
            for(auto const & cell : outer_cube.active_cell_iterators())
              cell->set_material_id(0);

            dealii::GridGenerator::merge_triangulations(
              inner_ball, outer_cube, blocks[s], 1.e-10, false /*copy_manifold_ids*/);
            dealii::GridTools::shift(center, blocks[s]);
            block_ptrs.push_back(&blocks[s]);
          }

          dealii::Triangulation<dim> hex_tria;
          if(block_ptrs.size() == 1)
            hex_tria.copy_triangulation(*block_ptrs[0]);
          else
            dealii::GridGenerator::merge_triangulations(block_ptrs,
                                                        hex_tria,
                                                        1.e-10,
                                                        false /*copy_manifold_ids*/);

          hex_tria.set_all_manifold_ids(dealii::numbers::flat_manifold_id);
          for(auto const & cell : hex_tria.active_cell_iterators())
          {
            for(unsigned int f : cell->face_indices())
            {
              if(cell->at_boundary(f))
              {
                cell->face(f)->set_boundary_id(0);
                continue;
              }
              // Tag interior faces lying on one of the sphere surfaces with that
              // sphere's SphericalManifold ID (1 + s).
              for(unsigned int s = 0; s < spheres.size(); ++s)
              {
                bool on_sphere = true;
                for(unsigned int v : cell->face(f)->vertex_indices())
                {
                  if(std::abs(cell->face(f)->vertex(v).distance(spheres[s].first) -
                              spheres[s].second) > 1.e-6 * spheres[s].second)
                  {
                    on_sphere = false;
                    break;
                  }
                }
                if(on_sphere)
                {
                  cell->face(f)->set_all_manifold_ids(
                    static_cast<dealii::types::manifold_id>(1 + s));
                  break;
                }
              }
            }
          }
          attach_sphere_manifolds(hex_tria);

          if(element_type == ElementType::Simplex)
          {
            // 24-tet (3D) / 8-tri (2D) barycentric-face split preserves exact
            // conformality across all merged hex faces and projects new face
            // centers onto each SphericalManifold. Refine flat BEFORE attaching
            // SphericalManifold on tria so serial partitioner and FullyDistributed
            // ranks pick identical interior octahedron diagonals at ref >= 2.
            dealii::GridGenerator::convert_hypercube_to_simplex_mesh(hex_tria, tria);
            tria.refine_global(global_refinements);
          }
          else
          {
            tria.copy_triangulation(hex_tria);
            attach_sphere_manifolds(tria);
            tria.refine_global(global_refinements);
          }
        }
        else if(element_type == ElementType::Simplex)
        {
          dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria,
                                                                      simplex_subdivisions,
                                                                      left,
                                                                      right);
          tria.refine_global(global_refinements);
        }
        else
        {
          dealii::GridGenerator::hyper_cube(tria, left, right);
          if(mesh_type == VarViscMeshType::Deformed or mesh_type == VarViscMeshType::Curved)
            apply_deformed_cube_manifold(tria, left, right, mesh_deformation, frequency);
          tria.refine_global(global_refinements);
          if(mesh_type == VarViscMeshType::Deformed)
            GridUtilities::remove_manifolds(tria);
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    if(mesh_type == VarViscMeshType::FittedSpheres)
    {
      auto project_and_attach = [&](dealii::Triangulation<dim> & tria) {
        attach_sphere_manifolds(tria);
        if(element_type == ElementType::Simplex)
        {
          // The mesh has been refined flat. Compute the vertices again level by level
          // from the moved vertices of the parent cells: the correction of new
          // vertices on the sphere decreases faster than the cell size. Moving only
          // the vertices on the sphere at the end inverts cells for ref >= 3.
          // The manifold IDs of lines are also known on ghost cells.
          for(unsigned int level = 0; level + 1 < tria.n_levels(); ++level)
            for(auto const & cell : tria.cell_iterators_on_level(level))
              if(cell->has_children())
                for(unsigned int const l : cell->line_indices())
                {
                  auto const         line = cell->line(l);
                  dealii::Point<dim> midpoint =
                    line->vertex(0) + 0.5 * (line->vertex(1) - line->vertex(0));

                  auto const mid = line->manifold_id();
                  if(mid >= 1 and mid <= spheres.size())
                  {
                    auto const & center = spheres[mid - 1].first;
                    auto const   dir    = midpoint - center;
                    midpoint            = center + (spheres[mid - 1].second / dir.norm()) * dir;
                  }
                  line->child(0)->vertex(1) = midpoint;
                }
        }
      };
      project_and_attach(*grid.triangulation);
      for(auto const & coarse_tria : grid.coarse_triangulations)
        project_and_attach(const_cast<dealii::Triangulation<dim> &>(*coarse_tria));
    }
    else if(element_type == ElementType::Simplex and
            (mesh_type == VarViscMeshType::Deformed or mesh_type == VarViscMeshType::Curved))
    {
      auto deform_simplex_tria = [&](dealii::Triangulation<dim> & tria) {
        apply_deformed_cube_manifold(tria, 0.0, 1.0, mesh_deformation, 2);
        if(mesh_type == VarViscMeshType::Deformed)
          GridUtilities::remove_manifolds(tria);
      };
      deform_simplex_tria(*grid.triangulation);
      for(auto const & coarse_tria : grid.coarse_triangulations)
        deform_simplex_tria(const_cast<dealii::Triangulation<dim> &>(*coarse_tria));
    }

    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() final
  {
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    if(forcing_type == ForcingType::LidDriven)
      this->boundary_descriptor->velocity->dirichlet_bc.insert(pair(0, new LidVelocityBC<dim>()));
    else
      this->boundary_descriptor->velocity->dirichlet_bc.insert(
        pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));

    this->boundary_descriptor->pressure->neumann_bc.insert(0);
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity.reset(
      new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    this->field_functions->analytical_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    bool const fitted_grid = (mesh_type == VarViscMeshType::FittedSpheres);
    this->field_functions->viscosity.reset(
      new PrescribedViscosityFunction<dim>(viscosity_profile,
                                           viscosity_min,
                                           viscosity_contrast,
                                           viscosity_transition_width,
                                           fitted_grid,
                                           n_random_sinkers,
                                           sinker_velocity));
    this->field_functions->material_viscosities.clear();
    if(fitted_grid and viscosity_transition_width == 0.0)
    {
      this->field_functions->material_viscosities[0] = viscosity_min;
      this->field_functions->material_viscosities[1] = viscosity_min * viscosity_contrast;
    }

    if(forcing_type == ForcingType::Buoyancy)
      this->field_functions->right_hand_side.reset(
        new BuoyancyBodyForce<dim>(viscosity_profile,
                                   viscosity_transition_width,
                                   fitted_grid,
                                   n_random_sinkers,
                                   sinker_velocity));
    else
      this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = 1.0;
    pp_data.output_data.directory        = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename         = this->output_parameters.filename;
    pp_data.output_data.write_divergence = true;
    pp_data.output_data.write_viscosity  = true;
    pp_data.output_data.degree           = this->param.degree_u;

    pp_data.mass_data.time_control_data.is_active        = true;
    pp_data.mass_data.time_control_data.start_time       = 0.0;
    pp_data.mass_data.time_control_data.trigger_interval = 1.0;
    pp_data.mass_data.directory                          = this->output_parameters.directory;
    pp_data.mass_data.filename                           = this->output_parameters.filename;

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessorVarVisc<dim, Number>(pp_data,
                                                   this->mpi_comm,
                                                   print_solution_norms,
                                                   num_visc_updates,
                                                   this->field_functions,
                                                   viscosity_min,
                                                   viscosity_contrast,
                                                   unsteady() ? time_step_size : 0.0));

    return pp;
  }

  EquationType           equation_type            = EquationType::Stokes;
  FormulationViscousTerm formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;

  ViscosityProfile viscosity_profile          = ViscosityProfile::MultiSinker;
  unsigned int     n_random_sinkers           = 8;
  double           viscosity_min              = 1.0;
  double           viscosity_contrast         = 1.0e6;
  double           viscosity_transition_width = 0.0;
  ForcingType      forcing_type               = ForcingType::Buoyancy;

  ElementType     element_type         = ElementType::Simplex;
  unsigned int    simplex_subdivisions = 2;
  VarViscMeshType mesh_type            = VarViscMeshType::Curved;
  double          mesh_deformation     = 0.05;

  SpatialDiscretization spatial_discretization = SpatialDiscretization::L2;

  bool use_divergence_penalty                   = false;
  bool use_continuity_penalty                   = false;
  bool penalty_terms_in_velocity_preconditioner = false;

  double             grad_div_coefficient = 1.0;
  GradDivFormulation grad_div_formulation = GradDivFormulation::AugmentationExactPreconditioner;
  GradDivWeighting   grad_div_weighting   = GradDivWeighting::Viscosity;
  GradDivTransferCorrection grad_div_transfer_correction = GradDivTransferCorrection::None;
  unsigned int              grad_div_transfer_correction_iterations = 2;

  double       linear_solver_abs_tol  = 1.e-14;
  double       linear_solver_rel_tol  = 1.e-10;
  unsigned int linear_solver_max_iter = 500;

  SchurComplementPreconditioner preconditioner_pressure_block =
    SchurComplementPreconditioner::InverseMassMatrix;
  bool iterative_solve_of_velocity_block = false;

  MultigridType             multigrid_type_velocity_block          = MultigridType::pMG;
  PSequenceType             multigrid_p_sequence_velocity_block    = PSequenceType::Bisect;
  unsigned int              multigrid_coarse_degree_velocity_block = 1;
  MultigridCoarseGridSolver multigrid_coarse_solver_velocity_block =
    MultigridCoarseGridSolver::Direct;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_velocity_block =
    MultigridCoarseGridDirectSolver::PETScMUMPSBLR;
  MultigridCoarseGridPreconditioner multigrid_coarse_preconditioner_velocity_block =
    MultigridCoarseGridPreconditioner::None;
  unsigned int multigrid_coarse_solver_max_iter = 0;
  double       multigrid_coarse_solver_rel_tol  = -1.0;

  MultigridSmoother      smoother_velocity_block = MultigridSmoother::Jacobi;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::VertexPatch;
  unsigned int smoother_iterations_velocity_block        = 1;
  double       smoother_relaxation_factor_velocity_block = 1.0;

  VertexPatchData patch_data;
  bool            print_solution_norms = false;
  unsigned int    num_visc_updates     = 0;

  // moving sinkers: unsteady Stokes problem
  bool
  unsteady() const
  {
    return sinker_velocity > 0.0;
  }

  double       sinker_velocity                     = 0.0;
  double       end_time                            = 0.1;
  double       time_step_size                      = 0.005;
  unsigned int update_prec_ts                      = 1;
  double       update_prec_iteration_growth_factor = 0.0;
  double       update_prec_cost_factor             = 0.0;
  bool         print_preconditioner_updates        = false;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_VARIABLE_VISCOSITY_APPLICATION_H_ */
