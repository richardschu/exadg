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
 * Vertex patch preconditioners, matrix-free patch operators (with_copies),
 * continuous and divergence-free patch levels, patch coloring, H(div)
 * condensed/direct vertex patches, and FullyDistributed SolutionTransfer +
 * MappingDoFVector transfer on locally refined 2d/3d hypercube and simplex
 * meshes with hanging subfaces.
 */

#include "vertex_patch_test_utilities.h"

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/numerics/vector_tools.h>

#include <exadg/grid/grid_utilities.h>
#include <exadg/operators/constraints.h>
#include <exadg/operators/solution_transfer.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_continuous_level.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>
#include <exadg/utilities/enum_utilities.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

using VectorType      = dealii::LinearAlgebra::distributed::Vector<double>;
using BlockVectorType = dealii::LinearAlgebra::distributed::BlockVector<double>;

namespace
{
template<int dim>
class HangingMeshSetup
{
public:
  HangingMeshSetup(MeshType const     mesh_type,
                   unsigned int const degree,
                   unsigned int const n_components,
                   ElementType const  element_type,
                   bool const         is_hdiv = false)
    : element_type(element_type), is_hdiv(is_hdiv)
  {
    GridData grid_data;
    grid_data.element_type       = element_type;
    grid_data.triangulation_type = (element_type == ElementType::Simplex) ?
                                     TriangulationType::FullyDistributed :
                                     TriangulationType::Distributed;
    grid_data.partitioning_type  = PartitioningType::z_order;
    grid_data.n_refine_global    = 0;
    grid_data.keep_serial_triangulation = element_type == ElementType::Simplex;

    GridUtilities::create_triangulation<dim>(grid,
                                             MPI_COMM_WORLD,
                                             grid_data,
                                             [&](dealii::Triangulation<dim> & tria,
                                                 GridUtilities::PeriodicFacePairs<dim> &,
                                                 unsigned int const,
                                                 std::vector<unsigned int> const &) {
                                               create_mesh(tria, mesh_type, 0, element_type);
                                             },
                                             {});

    // Locally refine the negative-octant corner cells to create hanging
    // subfaces in both 2d and 3d across MPI partition boundaries.
    for(auto & cell : grid.triangulation->active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        auto const c = cell->center();
        if(c[0] < 0.0 and c[1] < 0.0 and (dim == 2 or c[2] < 0.0))
          cell->set_refine_flag();
      }
    }
    GridUtilities::execute_coarsening_and_refinement(grid, grid_data, false);
    AssertThrow(grid.triangulation->has_hanging_nodes(),
                dealii::ExcMessage("Expected hanging nodes in test mesh."));

    GridUtilities::create_mapping(mapping, element_type, 1);

    if(is_hdiv)
      fe = create_finite_element_hdiv<dim>(element_type, degree);
    else
      fe = create_finite_element<dim>(element_type, true /* is_dg */, n_components, degree);

    dof_handler.reinit(*grid.triangulation);
    dof_handler.distribute_dofs(*fe);

    constraints.clear();
    if(is_hdiv)
    {
      add_hanging_node_and_periodicity_constraints(constraints, grid, dof_handler);
      std::map<dealii::types::boundary_id, dealii::ComponentMask> dirichlet_masks;
      dirichlet_masks[0] = dealii::ComponentMask();
      add_homogeneous_dirichlet_constraints(constraints, dof_handler, dirichlet_masks);
    }
    constraints.close();

    MatrixFreeData<dim, double> mf_data;
    mf_data.append_mapping_flags(
      Poisson::Operators::LaplaceKernel<dim, double, 1>::get_mapping_flags(true, true));
    mf_data.append_mapping_flags(MassKernel<dim, double>::get_mapping_flags());
    mf_data.append_mapping_flags(
      ConvDiff::Operators::ConvectiveKernel<dim, double>::get_mapping_flags());
    mf_data.append_mapping_flags(
      ConvDiff::Operators::DiffusiveKernel<dim, double>::get_mapping_flags(true, true));
    mf_data.append_mapping_flags(
      IncNS::Operators::ViscousKernel<dim, double>::get_mapping_flags(true, true));
    mf_data.append_mapping_flags(IncNS::Operators::GradDivKernel<dim, double>::get_mapping_flags());

    mf_data.insert_dof_handler(&dof_handler, "dof");
    mf_data.insert_constraint(&constraints, "dof");
    mf_data.insert_quadrature(*create_quadrature<dim>(element_type, degree + 1), "quad");

    matrix_free.reinit(*mapping,
                       mf_data.get_dof_handler_vector(),
                       mf_data.get_constraint_vector(),
                       mf_data.get_quadrature_vector(),
                       mf_data.data);
  }

  std::string
  describe() const
  {
    std::ostringstream str;
    str << (element_type == ElementType::Simplex ? "simplex" : "hypercube")
        << (is_hdiv ? " H(div)" : " DG") << ", dim = " << dim
        << ", components = " << fe->n_components() << ", degree = " << fe->degree
        << ", cells = " << grid.triangulation->n_global_active_cells()
        << ", dofs = " << dof_handler.n_dofs();
    return str.str();
  }

  ElementType const                           element_type;
  bool const                                  is_hdiv;
  Grid<dim>                                   grid;
  std::shared_ptr<dealii::Mapping<dim>>       mapping;
  std::shared_ptr<dealii::FiniteElement<dim>> fe;
  dealii::DoFHandler<dim>                     dof_handler;
  dealii::AffineConstraints<double>           constraints;
  dealii::MatrixFree<dim, double>             matrix_free;
};

template<int dim, int n_components>
std::shared_ptr<Poisson::LaplaceOperator<dim, double, n_components>>
make_laplace(HangingMeshSetup<dim> const & setup)
{
  static unsigned int const rank = (n_components == 1) ? 0 : 1;
  auto                      bc   = std::make_shared<Poisson::BoundaryDescriptor<rank, dim>>();
  bc->dirichlet_bc.insert(
    {0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components)});

  Poisson::LaplaceOperatorData<rank, dim> data;
  data.dof_index             = 0;
  data.quad_index            = 0;
  data.bc                    = bc;
  data.kernel_data.IP_factor = 1.0;

  auto op = std::make_shared<Poisson::LaplaceOperator<dim, double, n_components>>();
  op->initialize(setup.matrix_free, setup.constraints, data, false);
  return op;
}

template<int dim>
std::shared_ptr<ConvDiff::CombinedOperator<dim, double>>
make_conv_diff(HangingMeshSetup<dim> const & setup, double const diffusivity = 0.05)
{
  auto bc = std::make_shared<ConvDiff::BoundaryDescriptor<dim>>();
  bc->dirichlet_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)});

  dealii::Vector<double> velocity(dim);
  for(unsigned int d = 0; d < dim; ++d)
    velocity[d] = 2.0 / (d + 1.0);

  ConvDiff::CombinedOperatorData<dim> data;
  data.dof_index          = 0;
  data.quad_index         = 0;
  data.bc                 = bc;
  data.unsteady_problem   = true;
  data.convective_problem = true;
  data.diffusive_problem  = true;
  data.convective_kernel_data.formulation =
    ConvDiff::FormulationConvectiveTerm::DivergenceFormulation;
  data.convective_kernel_data.velocity_type = ConvDiff::TypeVelocityField::Function;
  data.convective_kernel_data.velocity =
    std::make_shared<dealii::Functions::ConstantFunction<dim>>(velocity);
  data.convective_kernel_data.numerical_flux_formulation =
    ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux;
  data.diffusive_kernel_data.IP_factor   = 1.0;
  data.diffusive_kernel_data.diffusivity = diffusivity;

  auto op = std::make_shared<ConvDiff::CombinedOperator<dim, double>>();
  op->initialize(setup.matrix_free, setup.constraints, data);
  op->set_scaling_factor_mass_operator(1.0);
  return op;
}

template<int dim>
std::shared_ptr<IncNS::MomentumOperator<dim, double>>
make_stokes_momentum(HangingMeshSetup<dim> const & setup, double const gamma)
{
  auto bc = std::make_shared<IncNS::BoundaryDescriptorU<dim>>();
  bc->dirichlet_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});

  IncNS::MomentumOperatorData<dim> data;
  data.dof_index                     = 0;
  data.quad_index                    = 0;
  data.bc                            = bc;
  data.viscous_problem               = true;
  data.viscous_kernel_data.IP_factor = 2.0;
  data.viscous_kernel_data.viscosity = 1.0;
  data.viscous_kernel_data.formulation_viscous_term =
    IncNS::FormulationViscousTerm::LaplaceFormulation;
  data.viscous_kernel_data.IP_formulation = IncNS::InteriorPenaltyFormulation::SIPG;
  data.grad_div_problem                   = (gamma > 0.0);
  data.grad_div_kernel_data.gamma         = gamma;

  auto op = std::make_shared<IncNS::MomentumOperator<dim, double>>();
  op->initialize(setup.matrix_free, setup.constraints, data, *setup.mapping);
  return op;
}

double
relative_diff(VectorType const & a, VectorType const & b)
{
  VectorType d = a;
  d -= b;
  return d.l2_norm() / std::max(1.e-30, b.l2_norm());
}

template<int dim, typename Operator>
void
verify_patch_operator_and_levels(HangingMeshSetup<dim> const &      setup,
                                 Operator const &                   op,
                                 std::string const &                label,
                                 dealii::ConditionalOStream const & pcout)
{
  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  Schwarz::PatchLayout<dim, double> layout;
  layout.reinit(setup.matrix_free, op.get_dof_index(), Schwarz::PatchType::Vertex);

  unsigned int const n_copies = layout.n_copies;
  BlockVectorType    src(n_copies), dst(n_copies);
  for(unsigned int i = 0; i < n_copies; ++i)
  {
    op.initialize_dof_vector(src.block(i));
    op.initialize_dof_vector(dst.block(i));
    fill_random(src.block(i), 19 * rank + i + 1);
  }
  src.collect_sizes();
  dst.collect_sizes();

  op.apply_patch_operator(dst, src, layout);

  PatchReference<dim> ref_indep, ref_layout;
  ref_indep.reinit_vertex_patches(op);
  ref_layout.reinit_layout_patches(op, layout.compute_patch_cells());

  pcout << "  " << label
        << " apply_patch_operator: " << check(ref_indep.relative_error(dst, src), 1.e-12) << " / "
        << check(ref_layout.relative_error(dst, src), 1.e-12) << std::endl;

  Schwarz::ContinuousLevel<dim, double> level;
  level.reinit(layout, setup.fe->degree, *setup.fe);

  BlockVectorType diag_level, probe_level, res_level;
  level.compute_diagonal(op, diag_level);
  level.initialize_dof_vector(probe_level);
  level.initialize_dof_vector(res_level);

  double max_diag_err = 0.0;
  for(dealii::types::global_dof_index i = 0; i < probe_level.block(0).size(); ++i)
  {
    probe_level.block(0) = 0.0;
    if(probe_level.block(0).in_local_range(i))
      probe_level.block(0)(i) = 1.0;

    src = 0.0;
    level.prolongate_to_dg(src, probe_level);
    op.apply_patch_operator(dst, src, layout);
    res_level.block(0) = 0.0;
    level.restrict_from_dg(res_level, dst);

    if(res_level.block(0).in_local_range(i))
    {
      max_diag_err =
        std::max(max_diag_err, std::abs(res_level.block(0)(i) - diag_level.block(0)(i)));
    }
  }
  max_diag_err           = dealii::Utilities::MPI::max(max_diag_err, MPI_COMM_WORLD);
  double const diag_norm = std::max(1.e-30, diag_level.block(0).linfty_norm());
  pcout << "  " << label << " ContinuousLevel diagonal: " << check(max_diag_err / diag_norm, 1.e-12)
        << std::endl;
}

template<int dim>
void
test_dg_hanging_nodes(MeshType const                     mesh_type,
                      unsigned int const                 degree,
                      ElementType const                  element_type,
                      dealii::ConditionalOStream const & pcout)
{
  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  {
    HangingMeshSetup<dim> setup(mesh_type, degree, 1, element_type);
    pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

    auto laplace = make_laplace<dim, 1>(setup);
    verify_patch_operator_and_levels(setup, *laplace, "Laplace", pcout);

    auto conv_diff = make_conv_diff<dim>(setup);
    verify_patch_operator_and_levels(setup, *conv_diff, "ConvDiff", pcout);

    // Compare matrix-free CG+Multigrid and GMRES+BlockJacobi (with_copies)
    // against Direct LU across Additive and SymmetricMultiplicative.
    VectorType src, ref, out;
    laplace->initialize_dof_vector(src);
    laplace->initialize_dof_vector(ref);
    laplace->initialize_dof_vector(out);
    fill_random(src, 41 * rank + 3);

    for(auto const comb :
        {VertexPatchCombination::Additive, VertexPatchCombination::SymmetricMultiplicative})
    {
      VertexPatchData d_direct;
      d_direct.combination = comb;
      d_direct.solver      = VertexPatchSolver::Direct;
      double err_cg        = 0.0;
      {
        VertexPatchPreconditioner<Poisson::LaplaceOperator<dim, double, 1>> p_direct(*laplace,
                                                                                     true,
                                                                                     d_direct);
        p_direct.vmult(ref, src);

        VertexPatchData d_cg = d_direct;
        d_cg.solver          = VertexPatchSolver::CG;
        d_cg.preconditioner  = VertexPatchSolverPreconditioner::Multigrid;
        d_cg.solver_data     = SolverData(300, 1.e-14, 1.e-10);
        VertexPatchPreconditioner<Poisson::LaplaceOperator<dim, double, 1>> p_cg(*laplace,
                                                                                 true,
                                                                                 d_cg);
        p_cg.vmult(out, src);
        err_cg = relative_diff(out, ref);
      }
      pcout << "  Laplace " << Utilities::enum_to_string(comb)
            << " CG+MG vs Direct: " << check(err_cg, 1.e-7) << std::endl;
    }

    // Downwind multiplicative GMRES+BlockJacobi on ConvDiff
    {
      VertexPatchData d_direct;
      d_direct.combination = VertexPatchCombination::Multiplicative;
      d_direct.ordering    = VertexPatchOrdering::Downwind;
      d_direct.solver      = VertexPatchSolver::Direct;
      double err_gmres     = 0.0;
      bool   converged     = false;
      {
        VertexPatchPreconditioner<ConvDiff::CombinedOperator<dim, double>> p_direct(*conv_diff,
                                                                                    true,
                                                                                    d_direct);
        p_direct.vmult(ref, src);

        VertexPatchData d_gmres = d_direct;
        d_gmres.solver          = VertexPatchSolver::GMRES;
        d_gmres.preconditioner  = VertexPatchSolverPreconditioner::BlockJacobi;
        d_gmres.solver_data     = SolverData(200, 1.e-14, 1.e-10);
        VertexPatchPreconditioner<ConvDiff::CombinedOperator<dim, double>> p_gmres(*conv_diff,
                                                                                   true,
                                                                                   d_gmres);
        p_gmres.vmult(out, src);
        err_gmres = relative_diff(out, ref);

        // Solve linear system with outer right-preconditioned GMRES
        VectorType u_exact, b, x;
        conv_diff->initialize_dof_vector(u_exact);
        conv_diff->initialize_dof_vector(b);
        conv_diff->initialize_dof_vector(x);
        dealii::ScalarFunctionFromFunctionObject<dim> const fn([](dealii::Point<dim> const & p) {
          return std::sin(2.0 * p[0] + 0.5) * std::cos(2.0 * p[1] - 0.3);
        });
        dealii::VectorTools::interpolate(*setup.mapping, setup.dof_handler, fn, u_exact);
        conv_diff->vmult(b, u_exact);

        dealii::ReductionControl                        ctrl(80, 1.e-30, 1.e-8, false, false);
        dealii::SolverGMRES<VectorType>::AdditionalData gmres_data(80, true);
        dealii::SolverGMRES<VectorType>                 solver(ctrl, gmres_data);
        solver.solve(*conv_diff, x, b, p_gmres);
        converged = (ctrl.last_step() <= 40);
      }
      pcout << "  ConvDiff Downwind GMRES vs Direct: " << check(err_gmres, 1.e-7)
            << ", outer GMRES converged: " << (converged ? "ok" : "slow") << std::endl;
    }
  }

  // 2d vector Stokes with grad-div + DivergenceFreeCorrection on hanging nodes
  if constexpr(dim == 2)
  {
    if(element_type == ElementType::Hypercube)
    {
      HangingMeshSetup<dim> setup(mesh_type, degree, dim, element_type);
      auto                  stokes = make_stokes_momentum<dim>(setup, 1.e3);
      verify_patch_operator_and_levels(setup, *stokes, "StokesGradDiv", pcout);

      VectorType src, ref, out;
      stokes->initialize_dof_vector(src);
      stokes->initialize_dof_vector(ref);
      stokes->initialize_dof_vector(out);
      fill_random(src, 53 * rank + 7);

      double err_df = 0.0;
      {
        VertexPatchPreconditioner<IncNS::MomentumOperator<dim, double>> p_direct(*stokes,
                                                                                 true,
                                                                                 VertexPatchData());
        p_direct.vmult(ref, src);

        VertexPatchData d_cg;
        d_cg.solver         = VertexPatchSolver::CG;
        d_cg.preconditioner = VertexPatchSolverPreconditioner::Multigrid;
        d_cg.solver_data    = SolverData(300, 1.e-14, 1.e-9);
        d_cg.multigrid.divergence_free_correction =
          VertexPatchDivergenceFreeCorrection::Multiplicative;
        VertexPatchPreconditioner<IncNS::MomentumOperator<dim, double>> p_cg(*stokes, true, d_cg);
        p_cg.vmult(out, src);
        err_df = relative_diff(out, ref);
      }
      pcout << "  StokesGradDiv CG+MG+DF vs Direct: " << check(err_df, 1.e-6) << std::endl;
    }
  }
}

template<int dim>
void
test_hdiv_hanging_nodes(ElementType const element_type, dealii::ConditionalOStream const & pcout)
{
  HangingMeshSetup<dim> setup(MeshType::Deformed, 1, dim, element_type, true /* is_hdiv */);
  pcout << "H(div) Deformed: " << setup.describe() << std::endl;

  auto stokes = make_stokes_momentum<dim>(setup, 1.e3);

  VectorType u_ref, rhs;
  stokes->initialize_dof_vector(u_ref);
  stokes->initialize_dof_vector(rhs);
  for(unsigned int i = 0; i < u_ref.locally_owned_size(); ++i)
  {
    auto const gd = u_ref.get_partitioner()->local_to_global(i);
    u_ref.local_element(i) =
      setup.constraints.is_constrained(gd) ? 0.0 : std::sin(0.37 * double(gd + 1));
  }
  stokes->vmult(rhs, u_ref);

  for(auto const solver_type : {VertexPatchSolver::Direct, VertexPatchSolver::Woodbury})
  {
    for(auto const comb :
        {VertexPatchCombination::Additive, VertexPatchCombination::SymmetricMultiplicative})
    {
      VertexPatchData data;
      data.solver      = solver_type;
      data.combination = comb;

      bool ok = false;
      {
        VertexPatchPreconditioner<IncNS::MomentumOperator<dim, double>> precond(*stokes,
                                                                                true,
                                                                                data);
        VectorType                                                      x;
        stokes->initialize_dof_vector(x);
        dealii::ReductionControl     ctrl(120, 1.e-30, 1.e-8, false, false);
        dealii::SolverCG<VectorType> cg(ctrl);
        cg.solve(*stokes, x, rhs, precond);
        ok = (ctrl.last_step() <= 60);
      }
      pcout << "  H(div) " << Utilities::enum_to_string(solver_type) << " "
            << Utilities::enum_to_string(comb) << ": " << (ok ? "ok" : "slow") << std::endl;
    }
  }
}

template<int dim>
void
test_fully_distributed_simplex_amr_transfer(dealii::ConditionalOStream const & pcout)
{
  GridData grid_data;
  grid_data.element_type       = ElementType::Simplex;
  grid_data.triangulation_type = TriangulationType::FullyDistributed;
  grid_data.partitioning_type  = PartitioningType::Metis;
  grid_data.n_refine_global    = 1;
  grid_data.keep_serial_triangulation = true;

  Grid<dim> grid;
  GridUtilities::create_triangulation<dim>(
    grid,
    MPI_COMM_WORLD,
    grid_data,
    [&](dealii::Triangulation<dim> & tria,
        GridUtilities::PeriodicFacePairs<dim> &,
        unsigned int const n_refine,
        std::vector<unsigned int> const &) {
      dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2, -1.0, 1.0);
      tria.refine_global(n_refine);
    },
    {});

  unsigned int const degree = 2;
  auto base_mapping = std::make_shared<dealii::MappingFE<dim>>(dealii::FE_SimplexP<dim>(degree));

  // Quadratic smooth displacement field -> quadratic MappingFECache geometry,
  // exactly representable across refinement and coarsening.
  dealii::VectorFunctionFromTensorFunctionObject<dim> const disp_fn(
    [](dealii::Point<dim> const & p) {
      dealii::Tensor<1, dim> d;
      d[0] = 0.05 * p[0] * p[1];
      d[1] = -0.04 * p[0] * p[0];
      if constexpr(dim == 3)
        d[2] = 0.03 * p[1] * p[2];
      return d;
    });

  auto mapping_dof_vec = std::make_shared<MappingDoFVector<dim, double>>(degree);
  mapping_dof_vec->initialize_mapping_from_function(*base_mapping, *grid.triangulation, disp_fn);
  grid.attach_mapping_dof_vector(mapping_dof_vec);

  auto fe_cg = create_finite_element<dim>(ElementType::Simplex, false, 1, degree);
  auto fe_dg = create_finite_element<dim>(ElementType::Simplex, true, 1, degree);

  dealii::DoFHandler<dim> dh_cg(*grid.triangulation);
  dealii::DoFHandler<dim> dh_dg(*grid.triangulation);
  dh_cg.distribute_dofs(*fe_cg);
  dh_dg.distribute_dofs(*fe_dg);

  // Quadratic function on the physical curved domain? Note: polynomial in
  // reference coordinates (hence quadratic in reference x on affine base cells
  // -> quadratic in physical coordinates when composed or evaluated at mapped
  // points; test exact quadratic in undeformed coordinates via reference FE).
  // Even better: linear function of physical coordinates x_phys is degree 2 in
  // reference coordinates because x_phys is degree 2 in reference coordinates!
  dealii::ScalarFunctionFromFunctionObject<dim> const exact_fn([](dealii::Point<dim> const & x) {
    double val = 1.2 + 0.7 * x[0] - 0.5 * x[1];
    if constexpr(dim == 3)
      val += 0.3 * x[2];
    return val;
  });

  auto const interpolate_physical = [&](dealii::DoFHandler<dim> const & dh, VectorType & vec) {
    dealii::IndexSet const rel = dealii::DoFTools::extract_locally_relevant_dofs(dh);
    VectorType             tmp(dh.locally_owned_dofs(), rel, MPI_COMM_WORLD);
    dealii::VectorTools::interpolate(*mapping_dof_vec->get_mapping(), dh, exact_fn, tmp);
    vec.reinit(dh.locally_owned_dofs(), MPI_COMM_WORLD);
    vec.copy_locally_owned_data_from(tmp);
  };

  VectorType u_cg, u_dg;
  interpolate_physical(dh_cg, u_cg);
  interpolate_physical(dh_dg, u_dg);

  unsigned int const cells_initial = grid.triangulation->n_global_active_cells();

  // Step A: Locally refine half of the domain on FullyDistributed + Metis.
  for(auto & cell : grid.triangulation->active_cell_iterators())
    if(cell->is_locally_owned() and cell->center()[0] < 0.0)
      cell->set_refine_flag();

  {
    SolutionTransfer<dim, VectorType> trans_cg(dh_cg);
    SolutionTransfer<dim, VectorType> trans_dg(dh_dg);
    std::vector<VectorType *>         ptrs_cg = {&u_cg};
    std::vector<VectorType *>         ptrs_dg = {&u_dg};
    trans_cg.prepare_coarsening_and_refinement(ptrs_cg);
    trans_dg.prepare_coarsening_and_refinement(ptrs_dg);

    GridUtilities::execute_coarsening_and_refinement(grid, grid_data, false);

    dh_cg.distribute_dofs(*fe_cg);
    dh_dg.distribute_dofs(*fe_dg);
    u_cg.reinit(dh_cg.locally_owned_dofs(), MPI_COMM_WORLD);
    u_dg.reinit(dh_dg.locally_owned_dofs(), MPI_COMM_WORLD);

    dealii::AffineConstraints<double> constr_cg;
    add_hanging_node_and_periodicity_constraints(constr_cg, grid, dh_cg);
    constr_cg.close();

    trans_cg.interpolate_after_coarsening_and_refinement(ptrs_cg, &constr_cg);
    trans_dg.interpolate_after_coarsening_and_refinement(ptrs_dg);
  }

  unsigned int const cells_refined = grid.triangulation->n_global_active_cells();
  AssertThrow(cells_refined > cells_initial, dealii::ExcInternalError());

  VectorType ref_cg, ref_dg;
  interpolate_physical(dh_cg, ref_cg);
  interpolate_physical(dh_dg, ref_dg);
  double const err_ref_cg = relative_diff(u_cg, ref_cg);
  double const err_ref_dg = relative_diff(u_dg, ref_dg);

  // Step B: Coarsen the refined region back AND refine the opposite half
  // simultaneously!
  for(auto & cell : grid.triangulation->active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    if(cell->level() > 1)
      cell->set_coarsen_flag();
    else if(cell->center()[0] > 0.5 and cell->center()[1] > 0.5)
      cell->set_refine_flag();
  }

  {
    SolutionTransfer<dim, VectorType> trans_cg(dh_cg);
    SolutionTransfer<dim, VectorType> trans_dg(dh_dg);
    std::vector<VectorType *>         ptrs_cg = {&u_cg};
    std::vector<VectorType *>         ptrs_dg = {&u_dg};
    trans_cg.prepare_coarsening_and_refinement(ptrs_cg);
    trans_dg.prepare_coarsening_and_refinement(ptrs_dg);

    GridUtilities::execute_coarsening_and_refinement(grid, grid_data, false);

    dh_cg.distribute_dofs(*fe_cg);
    dh_dg.distribute_dofs(*fe_dg);
    u_cg.reinit(dh_cg.locally_owned_dofs(), MPI_COMM_WORLD);
    u_dg.reinit(dh_dg.locally_owned_dofs(), MPI_COMM_WORLD);

    dealii::AffineConstraints<double> constr_cg;
    add_hanging_node_and_periodicity_constraints(constr_cg, grid, dh_cg);
    constr_cg.close();

    trans_cg.interpolate_after_coarsening_and_refinement(ptrs_cg, &constr_cg);
    trans_dg.interpolate_after_coarsening_and_refinement(ptrs_dg);
  }

  interpolate_physical(dh_cg, ref_cg);
  interpolate_physical(dh_dg, ref_dg);
  double const err_coarsen_cg = relative_diff(u_cg, ref_cg);
  double const err_coarsen_dg = relative_diff(u_dg, ref_dg);

  pcout << "FullyDistributed simplex AMR + MappingFECache (" << dim
        << "d): refine CG=" << check(err_ref_cg, 1.e-12) << " DG=" << check(err_ref_dg, 1.e-12)
        << ", coarsen+refine CG=" << check(err_coarsen_cg, 1.e-12)
        << " DG=" << check(err_coarsen_dg, 1.e-12) << std::endl;
}
} // namespace

int
main(int argc, char * argv[])
{
  try
  {
    // Silence SchwarzPreconditioner destructor diagnostics onto a null buffer
    // is not needed if we keep deterministic output; however outer GMRES/CG
    // iteration counts could vary by 1 iteration across MPI partitions, so
    // silence std::cout inside Schwarz destructors or redirect only pcout.
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    std::ostringstream         captured;
    dealii::ConditionalOStream pcout(captured,
                                     dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

    // Silence std::cout during preconditioner destructor summaries so golden
    // output is 100% independent of rank count and SIMD width.
    std::streambuf *   orig_buf = std::cout.rdbuf();
    std::ostringstream null_stream;
    std::cout.rdbuf(null_stream.rdbuf());

    test_dg_hanging_nodes<2>(MeshType::Deformed, 2, ElementType::Hypercube, pcout);
    test_dg_hanging_nodes<3>(MeshType::Deformed, 2, ElementType::Hypercube, pcout);
    test_dg_hanging_nodes<2>(MeshType::NonStandardOrientation, 2, ElementType::Simplex, pcout);
    test_dg_hanging_nodes<3>(MeshType::NonStandardOrientation, 2, ElementType::Simplex, pcout);

    test_hdiv_hanging_nodes<2>(ElementType::Hypercube, pcout);
    test_hdiv_hanging_nodes<2>(ElementType::Simplex, pcout);
    test_hdiv_hanging_nodes<3>(ElementType::Simplex, pcout);

    test_fully_distributed_simplex_amr_transfer<2>(pcout);
    test_fully_distributed_simplex_amr_transfer<3>(pcout);

    std::cout.rdbuf(orig_buf);
    if(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << captured.str();
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }

  return 0;
}
