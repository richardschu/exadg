/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef EXADG_OPERATORS_QUADRATURE_H_
#define EXADG_OPERATORS_QUADRATURE_H_

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/hp/q_collection.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/operators/finite_element.h>
#include <exadg/utilities/exceptions.h>

namespace ExaDG
{
/**
 * This function creates a Gauss-type quadrature rule depending on the ElementType and the number of
 * one-dimensional quadrature points.
 */
/**
 * Returns a collection with one quadrature rule per type of cell in the order of
 * get_reference_cells(). The rules of different types of cells have the same
 * points on shared faces.
 */
template<int dim>
std::shared_ptr<dealii::hp::QCollection<dim>>
create_quadrature(ElementType const & element_type, unsigned int const n_q_points_1d)
{
  auto quadrature = std::make_shared<dealii::hp::QCollection<dim>>();

  for(auto const & reference_cell : get_reference_cells<dim>(element_type))
  {
    if(reference_cell.is_hyper_cube())
      quadrature->push_back(dealii::QGauss<dim>(n_q_points_1d));
    else if(reference_cell.is_simplex())
      quadrature->push_back(dealii::QGaussSimplex<dim>(n_q_points_1d));
    else if constexpr(dim == 3)
    {
      if(reference_cell == dealii::ReferenceCells::Wedge)
        quadrature->push_back(dealii::QGaussWedge<dim>(n_q_points_1d));
      else
        quadrature->push_back(dealii::QGaussPyramid<dim>(n_q_points_1d));
    }
  }

  return quadrature;
}

/**
 * Same as above, but with the points at the support points of the continuous
 * or discontinuous finite elements returned by create_finite_element().
 */
template<int dim>
std::shared_ptr<dealii::hp::QCollection<dim>>
create_quadrature_at_support_points(ElementType const & element_type,
                                    unsigned int const  degree,
                                    bool const          is_dg = false)
{
  AssertThrow(element_type == ElementType::Hypercube or degree <= 3,
              dealii::ExcMessage("The quadrature at the support points of non-hypercube elements "
                                 "is only supported by dealii::MatrixFree up to degree 3."));

  auto quadrature = std::make_shared<dealii::hp::QCollection<dim>>();

  for(auto const & reference_cell : get_reference_cells<dim>(element_type))
  {
    if(reference_cell.is_hyper_cube())
    {
      if(element_type == ElementType::Mixed and not is_dg)
        quadrature->push_back(dealii::QIterated<dim>(dealii::QTrapezoid<1>(), degree));
      else
        quadrature->push_back(dealii::QGaussLobatto<dim>(degree + 1));
    }
    else if(reference_cell.is_simplex())
      quadrature->push_back(
        dealii::Quadrature<dim>(dealii::FE_SimplexP<dim>(degree).get_unit_support_points()));
    else if constexpr(dim == 3)
    {
      if(reference_cell == dealii::ReferenceCells::Wedge)
        quadrature->push_back(
          dealii::Quadrature<dim>(dealii::FE_WedgeP<dim>(degree).get_unit_support_points()));
      else
        quadrature->push_back(
          dealii::Quadrature<dim>(dealii::FE_PyramidP<dim>(degree).get_unit_support_points()));
    }
  }

  return quadrature;
}

} // namespace ExaDG

#endif /* EXADG_OPERATORS_QUADRATURE_H_ */
