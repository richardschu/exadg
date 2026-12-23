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

#ifndef EXADG_OPERATORS_FINITE_ELEMENT_H_
#define EXADG_OPERATORS_FINITE_ELEMENT_H_

// C/C++
#include <memory>

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/hp/fe_collection.h>

// ExaDG
#include <exadg/grid/grid_data.h>

namespace ExaDG
{
/**
 * Creates and returns a shared pointer to dealii::FiniteElement<dim> depending on the element type,
 * the type of function space, the number of components of the solution field, and the polynomial
 * degree of the shape functions. Regarding the function space, the code assumes an H^1 conforming
 * space (Continuous Galerkin) if is_dg (= L^2-conforming space, Discontinuous Galerkin) is false.
 */
/**
 * Returns the types of cells in the order used by all collections of finite
 * elements and quadrature rules. The active FE index of a cell is the position
 * of its reference cell in this vector.
 */
template<int dim>
std::vector<dealii::ReferenceCell<dim>>
get_reference_cells(ElementType const & element_type);

/**
 * Returns a collection with one finite element per type of cell, i.e., with a
 * single finite element for ElementType::Hypercube and ElementType::Simplex.
 */
template<int dim>
std::shared_ptr<dealii::hp::FECollection<dim>>
create_finite_element(ElementType const & element_type,
                      bool const          is_dg,
                      unsigned int const  n_components,
                      unsigned int const  degree);

/**
 * Creates and returns a shared pointer to an H(div) conforming
 * dealii::FiniteElement<dim> with normal component of polynomial degree
 * degree: FE_RaviartThomasNodal(degree - 1) on hypercubes and
 * FE_SimplexBDM(degree) on simplices.
 */
template<int dim>
std::shared_ptr<dealii::hp::FECollection<dim>>
create_finite_element_hdiv(ElementType const & element_type, unsigned int const degree);

/**
 * Returns the type of elements a collection created by create_finite_element()
 * or create_finite_element_hdiv() belongs to.
 */
template<int dim>
inline ElementType
get_element_type(dealii::hp::FECollection<dim> const & fe)
{
  if(fe.size() > 1)
    return ElementType::Mixed;
  else
    return fe[0].reference_cell().is_simplex() ? ElementType::Simplex : ElementType::Hypercube;
}

/**
 * Distributes the degrees of freedom, where each cell uses the finite element
 * of the collection with the same reference cell.
 */
template<int dim>
void
distribute_dofs(dealii::DoFHandler<dim> & dof_handler, dealii::hp::FECollection<dim> const & fe);

unsigned int
get_dofs_per_element_simplex_scalar(unsigned int const n_points_1d, unsigned int const dim);

double
get_dofs_per_element(ExaDG::ElementType const element_type,
                     bool const               is_dg,
                     unsigned int const       n_components,
                     unsigned int const       degree,
                     unsigned int const       dim);

} // namespace ExaDG

#endif /* EXADG_OPERATORS_FINITE_ELEMENT_H_ */
