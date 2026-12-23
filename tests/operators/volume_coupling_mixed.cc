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
 * Volume coupling of flow and acoustics on meshes that are not nested and
 * consist of several types of cells:
 *  - transfer between the meshes: polynomials are prolongated exactly, and the
 *    restriction is the transpose of the prolongation,
 *  - aero-acoustic source term: the source term integrated on the mesh of the
 *    fluid and restricted to the acoustic mesh is exact when tested with
 *    polynomials.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

// ExaDG
#include <exadg/aero_acoustic/calculators/source_term_calculator.h>
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>

namespace ExaDG
{
using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;

template<int dim>
class Polynomial : public dealii::Function<dim>
{
public:
  Polynomial(unsigned int const degree, unsigned int const n_components)
    : dealii::Function<dim>(n_components), degree(degree)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double base = 1.0 + component;
    for(unsigned int d = 0; d < dim; ++d)
      base += (0.3 + 0.4 * d) * p[d];
    return std::pow(base, degree);
  }

private:
  unsigned int const degree;
};

// Mesh, mapping, and DoFs of one side of the transfer
template<int dim>
struct Side
{
  Side(ElementType const  element_type,
       unsigned int const n_cells,
       bool const         is_dg,
       unsigned int const n_components,
       unsigned int const degree,
       MPI_Comm const &   mpi_comm)
  {
    GridData grid_data;
    grid_data.triangulation_type = TriangulationType::FullyDistributed;
    grid_data.element_type       = element_type;

    GridUtilities::create_triangulation<dim>(
      grid,
      mpi_comm,
      grid_data,
      [&](dealii::Triangulation<dim> & tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> &,
          unsigned int const,
          std::vector<unsigned int> const &) {
        dealii::Point<dim> p1, p2;
        for(unsigned int d = 0; d < dim; ++d)
          p2[d] = 1.0;
        create_subdivided_hyper_rectangle(
          tria, std::vector<unsigned int>(dim, n_cells), p1, p2, element_type);
      },
      {});

    GridUtilities::create_mapping(mapping, element_type, 1);

    fe          = create_finite_element<dim>(element_type, is_dg, n_components, degree);
    dof_handler = std::make_shared<dealii::DoFHandler<dim>>(*grid.triangulation);
    distribute_dofs(*dof_handler, *fe);
  }

  void
  initialize(VectorType & vector) const
  {
    vector.reinit(dof_handler->locally_owned_dofs(),
                  dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler),
                  dof_handler->get_mpi_communicator());
  }

  Grid<dim>                                      grid;
  std::shared_ptr<dealii::Mapping<dim>>          mapping;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe;
  std::shared_ptr<dealii::DoFHandler<dim>>       dof_handler;
};

template<int dim>
void
run(ElementType const  type_fine,
    ElementType const  type_coarse,
    bool const         is_dg,
    unsigned int const n_components,
    MPI_Comm const &   mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  pcout << "  " << Utilities::enum_to_string(type_coarse) << " to "
        << Utilities::enum_to_string(type_fine) << (is_dg ? ", DG" : ", CG") << ", " << n_components
        << " component(s):";

  for(unsigned int degree = 1; degree <= 3; ++degree)
  {
    Side<dim> const fine(type_fine, 5, is_dg, n_components, degree, mpi_comm);
    Side<dim> const coarse(type_coarse, 4, is_dg, n_components, degree, mpi_comm);

    dealii::MGTwoLevelTransferNonNested<dim, VectorType> transfer;
    transfer.reinit(*fine.dof_handler, *coarse.dof_handler, *fine.mapping, *coarse.mapping);

    VectorType vec_fine, vec_fine_exact, vec_coarse;
    fine.initialize(vec_fine);
    fine.initialize(vec_fine_exact);
    coarse.initialize(vec_coarse);

    Polynomial<dim> const function(degree, n_components);
    Utilities::interpolate(*fine.mapping, *fine.dof_handler, function, vec_fine_exact);
    Utilities::interpolate(*coarse.mapping, *coarse.dof_handler, function, vec_coarse);

    transfer.prolongate_and_add(vec_fine, vec_coarse);
    vec_fine -= vec_fine_exact;
    double const error = vec_fine.linfty_norm() / vec_fine_exact.linfty_norm();

    VectorType fine_random(vec_fine), coarse_random(vec_coarse), vec_coarse_result(vec_coarse);
    for(auto const i : fine_random.locally_owned_elements())
      fine_random[i] = std::sin(1.0 + i);
    for(auto const i : coarse_random.locally_owned_elements())
      coarse_random[i] = std::cos(1.0 + i);
    vec_fine          = 0.0;
    vec_coarse_result = 0.0;
    transfer.prolongate_and_add(vec_fine, coarse_random);
    transfer.restrict_and_add(vec_coarse_result, fine_random);
    double const difference = std::abs(vec_fine * fine_random - vec_coarse_result * coarse_random) /
                              (vec_fine.l2_norm() * fine_random.l2_norm());

    if(error < 1.e-10 and difference < 1.e-12)
      pcout << " OK";
    else
      pcout << " FAILED (error " << error << ", transpose " << difference << ")";
  }

  pcout << std::endl;
}

template<int dim>
void
run_source_term(ElementType const type_fluid,
                ElementType const type_acoustic,
                MPI_Comm const &  mpi_comm)
{
  unsigned int const degree     = 2;
  unsigned int const n_q_points = 4;
  double const       density    = 1.3;
  double const       speed      = 2.0;

  Side<dim> const pressure(type_fluid, 5, true, 1, degree, mpi_comm);
  Side<dim> const acoustic(type_acoustic, 4, true, 1, degree, mpi_comm);

  std::shared_ptr<dealii::hp::FECollection<dim>> const fe_velocity =
    create_finite_element<dim>(type_fluid, true, dim, degree);
  dealii::DoFHandler<dim> dof_handler_velocity(*pressure.grid.triangulation);
  distribute_dofs(dof_handler_velocity, *fe_velocity);

  std::shared_ptr<dealii::hp::QCollection<dim>> const quadrature =
    create_quadrature<dim>(type_fluid, n_q_points);

  dealii::AffineConstraints<double> constraints;
  constraints.close();

  MatrixFreeData<dim, double> matrix_free_data;
  MappingFlags                flags;
  flags.cells =
    dealii::update_JxW_values | dealii::update_gradients | dealii::update_quadrature_points;
  matrix_free_data.append_mapping_flags(flags);
  matrix_free_data.insert_dof_handler(pressure.dof_handler.get(), "p");
  matrix_free_data.insert_dof_handler(&dof_handler_velocity, "u");
  matrix_free_data.insert_constraint(&constraints, "p");
  matrix_free_data.insert_constraint(&constraints, "u");
  matrix_free_data.insert_quadrature(*quadrature, "q");

  dealii::MatrixFree<dim, double> matrix_free;
  matrix_free.reinit(*pressure.mapping,
                     matrix_free_data.get_dof_handler_vector(),
                     matrix_free_data.get_constraint_vector(),
                     matrix_free_data.get_quadrature_vector(),
                     matrix_free_data.data);

  Polynomial<dim> const function_p(2, 1), function_dpdt(1, 1), function_u(2, dim),
    function_test(2, 1);

  VectorType p, dpdt, u, test, source_fluid, source_acoustic;
  matrix_free.initialize_dof_vector(p, 0);
  matrix_free.initialize_dof_vector(dpdt, 0);
  matrix_free.initialize_dof_vector(source_fluid, 0);
  matrix_free.initialize_dof_vector(u, 1);
  acoustic.initialize(test);
  acoustic.initialize(source_acoustic);

  Utilities::interpolate(*pressure.mapping, *pressure.dof_handler, function_p, p);
  Utilities::interpolate(*pressure.mapping, *pressure.dof_handler, function_dpdt, dpdt);
  Utilities::interpolate(*pressure.mapping, dof_handler_velocity, function_u, u);
  Utilities::interpolate(*acoustic.mapping, *acoustic.dof_handler, function_test, test);

  AeroAcoustic::SourceTermCalculatorData<dim> data;
  data.dof_index_pressure  = 0;
  data.dof_index_velocity  = 1;
  data.quad_index          = 0;
  data.density             = density;
  data.speed_of_sound      = speed;
  data.consider_convection = true;
  data.blend_in            = false;

  AeroAcoustic::SourceTermCalculator<dim, double> calculator;
  calculator.setup(matrix_free, data);
  calculator.evaluate_integrate(source_fluid, u, p, dpdt, 0.0);

  dealii::MGTwoLevelTransferNonNested<dim, VectorType> transfer;
  transfer.reinit(*pressure.dof_handler,
                  *acoustic.dof_handler,
                  *pressure.mapping,
                  *acoustic.mapping);
  transfer.restrict_and_add(source_acoustic, source_fluid);

  // reference solution on the unit cube
  dealii::QGauss<dim> const gauss(n_q_points);
  double                    reference = 0.0;
  for(unsigned int q = 0; q < gauss.size(); ++q)
  {
    dealii::Point<dim> const x = gauss.point(q);

    double base = 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      base += (0.3 + 0.4 * d) * x[d];

    double source = function_dpdt.value(x, 0);
    for(unsigned int d = 0; d < dim; ++d)
      source += function_u.value(x, d) * 2.0 * base * (0.3 + 0.4 * d);

    reference -= density / (speed * speed) * source * function_test.value(x, 0) * gauss.weight(q);
  }

  double const error = std::abs(test * source_acoustic - reference) / std::abs(reference);

  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    std::cout << "  source term, " << Utilities::enum_to_string(type_fluid) << " to "
              << Utilities::enum_to_string(type_acoustic) << ": ";
    if(error < 1.e-10)
      std::cout << "OK" << std::endl;
    else
      std::cout << "FAILED (error " << error << ")" << std::endl;
  }
}

template<int dim>
void
run(MPI_Comm const & mpi_comm)
{
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::cout << dim << "d, degrees 1 to 3" << std::endl;

  for(unsigned int const n_components : {1, dim})
  {
    for(bool const is_dg : {true, false})
    {
      run<dim>(ElementType::Mixed, ElementType::Mixed, is_dg, n_components, mpi_comm);
      run<dim>(ElementType::Mixed, ElementType::Hypercube, is_dg, n_components, mpi_comm);
      run<dim>(ElementType::Hypercube, ElementType::Mixed, is_dg, n_components, mpi_comm);
      run<dim>(ElementType::Simplex, ElementType::Mixed, is_dg, n_components, mpi_comm);
      run<dim>(ElementType::Simplex, ElementType::Simplex, is_dg, n_components, mpi_comm);
    }
  }

  run_source_term<dim>(ElementType::Mixed, ElementType::Mixed, mpi_comm);
  run_source_term<dim>(ElementType::Mixed, ElementType::Hypercube, mpi_comm);
  run_source_term<dim>(ElementType::Hypercube, ElementType::Mixed, mpi_comm);
}
} // namespace ExaDG

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    ExaDG::run<2>(MPI_COMM_WORLD);
    ExaDG::run<3>(MPI_COMM_WORLD);
  }
  catch(std::exception const & exc)
  {
    std::cerr << std::endl << exc.what() << std::endl;
    return 1;
  }

  return 0;
}
