/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_OPERATORS_INTERIOR_PENALTY_PARAMETER_H_
#define EXADG_OPERATORS_INTERIOR_PENALTY_PARAMETER_H_

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/q_collection.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/grid/grid_data.h>

namespace ExaDG
{
namespace IP // IP = interior penalty
{
/*
 *  This function returns the penalty factor of the interior penalty method for
 *  a given polynomial degree of the shape functions and a type of cell.
 */
template<int dim, typename Number>
Number
get_penalty_factor(unsigned int const degree, dealii::ReferenceCell<dim> const & reference_cell)
{
  if(reference_cell.is_simplex())
  {
    // use penalty factor for simplex elements according to K. Shahbazi, An explicit expression for
    // the penalty parameter of the interior penalty method, Journal of Computational Physics 205,
    // 401–407, 2005.
    return (degree + 1.0) * (degree + dim) / dim;
  }
  else
  {
    // use penalty factor for hypercube elements according to K. Hillewaert, Development of the
    // discontinuous Galerkin method for high-resolution, large scale CFD and acoustics in
    // industrial geometries, PhD thesis, Univ. de Louvain, 2013. This factor is an upper bound for
    // wedges and pyramids with degree <= 3.
    return (degree + 1.0) * (degree + 1.0);
  }
}

/*
 *  This function returns the penalty factor of the interior penalty method for
 *  a given polynomial degree of the shape functions, a specified penalty factor
 *  (scaling factor) and the dimension of the problem.
 *
 *  For ElementType::Mixed, the factor depends on the cell and is contained in
 *  the values computed by calculate_penalty_parameter(), such that this
 *  function only returns the scaling factor.
 */
template<int dim, typename Number>
Number
get_penalty_factor(unsigned int const degree, ElementType element_type, Number const factor = 1.0)
{
  if(element_type == ElementType::Simplex)
    return factor *
           get_penalty_factor<dim, Number>(degree, dealii::ReferenceCells::get_simplex<dim>());
  else if(element_type == ElementType::Hypercube)
    return factor *
           get_penalty_factor<dim, Number>(degree, dealii::ReferenceCells::get_hypercube<dim>());
  else
    return factor;
}

/*
 *  This function calculates the penalty parameter of the interior
 *  penalty method for each cell.
 *
 *  The values of ghost cells are obtained from their owner, since faces of
 *  ghost cells without a locally stored neighbor can not be distinguished from
 *  faces at the boundary (fully distributed triangulations). Hence, this
 *  function has to be called by all processes, also if they have no cells.
 */
template<int dim, typename Number>
void
calculate_penalty_parameter(
  dealii::AlignedVector<dealii::VectorizedArray<Number>> & array_penalty_parameter,
  dealii::MatrixFree<dim, Number> const &                  matrix_free,
  unsigned int const                                       dof_index = 0)
{
  unsigned int n_cells = matrix_free.n_cell_batches() + matrix_free.n_ghost_cell_batches();
  array_penalty_parameter.resize(n_cells);

  dealii::Mapping<dim> const &          mapping = *matrix_free.get_mapping_info().mapping;
  dealii::hp::FECollection<dim> const & fe_collection =
    matrix_free.get_dof_handler(dof_index).get_fe_collection();

  std::vector<std::unique_ptr<dealii::FEValues<dim>>>     fe_values_collection;
  std::vector<std::unique_ptr<dealii::FEFaceValues<dim>>> fe_face_values_collection;
  std::vector<Number>                                     cell_factors;

  for(unsigned int i = 0; i < fe_collection.size(); ++i)
  {
    dealii::FiniteElement<dim> const & fe = fe_collection[i];

    dealii::ReferenceCell const reference_cell = fe.reference_cell();
    AssertThrow(reference_cell != dealii::ReferenceCells::Invalid<dim>,
                dealii::ExcMessage("Invalid reference cell."));

    fe_values_collection.push_back(std::make_unique<dealii::FEValues<dim>>(
      mapping,
      fe,
      reference_cell.get_gauss_type_quadrature(fe.degree + 1),
      dealii::update_JxW_values));

    // the faces of wedges and pyramids have different shapes
    dealii::hp::QCollection<dim - 1> face_quadrature;
    if(reference_cell.is_hyper_cube() or reference_cell.is_simplex())
      face_quadrature.push_back(
        reference_cell.face_reference_cell(0).get_gauss_type_quadrature(fe.degree + 1));
    else
      for(unsigned int const f : reference_cell.face_indices())
        face_quadrature.push_back(
          reference_cell.face_reference_cell(f).get_gauss_type_quadrature(fe.degree + 1));

    fe_face_values_collection.push_back(std::make_unique<dealii::FEFaceValues<dim>>(
      mapping, fe, face_quadrature, dealii::update_JxW_values));

    cell_factors.push_back(
      fe_collection.size() > 1 ? get_penalty_factor<dim, Number>(fe.degree, reference_cell) : 1.0);
  }

  dealii::Triangulation<dim> const & tria =
    matrix_free.get_dof_handler(dof_index).get_triangulation();
  unsigned int const level    = matrix_free.get_mg_level();
  bool const         on_level = (level != dealii::numbers::invalid_unsigned_int);

  dealii::LinearAlgebra::distributed::Vector<Number> cell_values(
    on_level ? tria.global_level_cell_index_partitioner(level).lock() :
               tria.global_active_cell_index_partitioner().lock());

  auto const get_cell_index = [&](auto const & cell) {
    return on_level ? cell->global_level_cell_index() : cell->global_active_cell_index();
  };

  for(unsigned int i = 0; i < matrix_free.n_cell_batches(); ++i)
  {
    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(i); ++v)
    {
      typename dealii::DoFHandler<dim>::cell_iterator cell =
        matrix_free.get_cell_iterator(i, v, dof_index);

      unsigned int const fe_index = fe_collection.size() > 1 ? cell->active_fe_index() : 0;

      dealii::FEValues<dim> &     fe_values      = *fe_values_collection[fe_index];
      dealii::FEFaceValues<dim> & fe_face_values = *fe_face_values_collection[fe_index];

      fe_values.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell));

      // calculate cell volume
      Number volume = 0;
      for(unsigned int const q : fe_values.quadrature_point_indices())
      {
        volume += fe_values.JxW(q);
      }

      // calculate surface area
      Number surface_area = 0;
      for(unsigned int const f : cell->face_indices())
      {
        fe_face_values.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell), f);
        Number const factor =
          (cell->at_boundary(f) and not(cell->has_periodic_neighbor(f))) ? 1. : 0.5;
        for(unsigned int const q : fe_face_values.quadrature_point_indices())
        {
          surface_area += fe_face_values.JxW(q) * factor;
        }
      }

      cell_values(get_cell_index(cell)) = surface_area / volume * cell_factors[fe_index];
    }
  }

  cell_values.update_ghost_values();

  for(unsigned int i = 0; i < n_cells; ++i)
    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(i); ++v)
      array_penalty_parameter[i][v] =
        cell_values(get_cell_index(matrix_free.get_cell_iterator(i, v, dof_index)));
}

} // namespace IP
} // namespace ExaDG

#endif /* EXADG_OPERATORS_INTERIOR_PENALTY_PARAMETER_H_ */
