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
 * The matrix-free patch operator applied to random copies equals
 * R_P A R_P^T of the assembled operator on every vertex patch and every cell
 * patch, with the patches collected independently of
 * VertexPatch::PatchLayout and from its patch -> cells data. Laplace (1
 * and dim components), convection-diffusion (non-symmetric) and mass
 * operator (no face integrals); Cartesian, deformed and non-standard
 * orientation meshes of hypercubes (active mesh and multigrid level) and of
 * simplices (active mesh).
 */

#include "vertex_patch_test_utilities.h"


using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

template<int dim, typename Operator>
void
check_operator(Operator const &                   op,
               Setup<dim, double> const &         setup,
               std::string const &                name,
               dealii::ConditionalOStream const & pcout)
{
  typedef dealii::LinearAlgebra::distributed::BlockVector<double> BlockVectorType;

  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  for(auto const type : {VertexPatch::PatchType::Vertex, VertexPatch::PatchType::Cell})
  {
    VertexPatch::PatchLayout<dim, double> layout;
    layout.reinit(setup.matrix_free, op.get_dof_index(), type);

    unsigned int const n_copies = layout.n_copies;

    BlockVectorType src(n_copies), dst(n_copies);
    for(unsigned int i = 0; i < n_copies; ++i)
    {
      op.initialize_dof_vector(src.block(i));
      op.initialize_dof_vector(dst.block(i));
      fill_random(src.block(i), 17 * rank + i);
    }
    src.collect_sizes();
    dst.collect_sizes();

    op.apply_patch_operator(dst, src, layout);

    // reference independent of the layout
    PatchReference<dim> reference;
    if(type == VertexPatch::PatchType::Vertex)
      reference.reinit_vertex_patches(op);
    else
      reference.reinit_cell_patches(op);

    // reference from the cells of the patches of the layout
    PatchReference<dim> reference_layout;
    reference_layout.reinit_layout_patches(op, layout.compute_patch_cells());

    unsigned int const n_patches =
      dealii::Utilities::MPI::sum(reference.n_patches(), MPI_COMM_WORLD);
    unsigned int const n_patches_layout =
      dealii::Utilities::MPI::sum(reference_layout.n_patches(), MPI_COMM_WORLD);

    pcout << "  " << std::left << std::setw(20) << name << std::setw(7)
          << (type == VertexPatch::PatchType::Vertex ? "vertex" : "cell")
          << " patches: " << std::setw(5) << n_patches
          << " error: " << check(reference.relative_error(dst, src), 1e-12) << ", layout cells: "
          << (n_patches_layout == n_patches ?
                check(reference_layout.relative_error(dst, src), 1e-12) :
                "patch count " + std::to_string(n_patches_layout))
          << std::endl;
  }
}

template<int dim>
void
test(MeshType const     mesh_type,
     unsigned int const n_refinements,
     unsigned int const degree,
     unsigned int const level        = dealii::numbers::invalid_unsigned_int,
     ElementType const  element_type = ElementType::Hypercube)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  {
    Setup<dim, double> setup(mesh_type, n_refinements, degree, 1, level, false, element_type);
    pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

    check_operator<dim>(*create_laplace_operator<dim, double, 1>(setup), setup, "Laplace", pcout);
    check_operator<dim>(*create_convection_diffusion_operator<dim, double>(setup),
                        setup,
                        "ConvectionDiffusion",
                        pcout);

    MassOperatorData<dim, double> mass_data;
    MassOperator<dim, 1, double>  mass;
    mass.initialize(setup.matrix_free, setup.constraints, mass_data);
    check_operator<dim>(mass, setup, "Mass", pcout);
  }

  {
    Setup<dim, double> setup(mesh_type, n_refinements, degree, dim, level, false, element_type);
    pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

    check_operator<dim>(*create_laplace_operator<dim, double, dim>(setup),
                        setup,
                        "Laplace vector",
                        pcout);
  }

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2>(MeshType::Cartesian, 1, 2);
    test<2>(MeshType::Deformed, 1, 3);
    // refined, this 2d mesh has boundary faces with invalid boundary ids
    test<2>(MeshType::NonStandardOrientation, 0, 2);
    test<2>(MeshType::Cartesian, 2, 2, 1);

    test<3>(MeshType::Cartesian, 1, 2);
    test<3>(MeshType::Deformed, 1, 2);
    test<3>(MeshType::NonStandardOrientation, 1, 2);
    test<3>(MeshType::Cartesian, 2, 1, 1);

    unsigned int const active = dealii::numbers::invalid_unsigned_int;
    test<2>(MeshType::Cartesian, 1, 2, active, ElementType::Simplex);
    test<2>(MeshType::Deformed, 1, 3, active, ElementType::Simplex);
    test<2>(MeshType::NonStandardOrientation, 1, 2, active, ElementType::Simplex);

    test<3>(MeshType::Cartesian, 1, 2, active, ElementType::Simplex);
    test<3>(MeshType::Deformed, 1, 2, active, ElementType::Simplex);
    test<3>(MeshType::NonStandardOrientation, 1, 2, active, ElementType::Simplex);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
