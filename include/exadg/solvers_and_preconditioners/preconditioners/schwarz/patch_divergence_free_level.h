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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_DIVERGENCE_FREE_LEVEL_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_DIVERGENCE_FREE_LEVEL_H_

// C/C++
#include <array>
#include <vector>

// deal.II
#include <deal.II/base/quadrature.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_continuous_level.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Divergence-free patch space for all vertex patches at once (2d
 * quadrilaterals): the curls u = curl psi = (d psi / dy, -d psi / dx) of
 * continuous stream functions psi of degree k on each patch, where k is the
 * degree of the discontinuous velocity element (dim components of a nodal
 * base element). The stream functions have the slots of a scalar
 * ContinuousLevel of degree k that is free on the domain boundary: they
 * vanish on the boundary of the patch in the interior of the domain. On
 * affine meshes, the curls of these functions contain the kernel of the
 * grad-div term on the patch, also on patches touching boundaries without a
 * penalty on the normal velocity (Neumann). On boundaries with such a penalty
 * (Dirichlet), the grad-div term does not vanish on the curls of stream
 * functions that are nonzero there.
 *
 * The transfer C (prolongate_to_dg()) interpolates curl psi at the support
 * points of the discontinuous element on each cell, with the gradients of
 * the continuous element on the reference cell and the inverse Jacobians of
 * the mapping of the MatrixFree object. On affine cells, curl psi is in Q_k^2
 * and C is exact. Then C psi is divergence-free, has continuous normal
 * components across the interior faces of the patch and zero normal
 * components on the patch boundary in the interior of the domain, i.e., the
 * grad-div term vanishes on C psi except for normal components on domain
 * boundaries with prescribed normal velocity. On non-affine cells, C psi is
 * only an interpolation of a divergence-free field. restrict_from_dg() is the
 * exact transpose C^T, and ContinuousLevelMatrix gives the Galerkin operator
 * C^T A C of the discontinuous patch operator A.
 *
 * Level vectors are block vectors with one block, see ContinuousLevel.
 */
template<int dim, typename Number>
class DivergenceFreeLevel
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  typedef dealii::VectorizedArray<Number>                         VectorizedArrayType;
  typedef dealii::AlignedVector<VectorizedArrayType>              LocalVector;

  static unsigned int const n_lanes = VectorizedArrayType::size();

  /*
   * `fe_dg` is the discontinuous velocity element of the patch operator:
   * dim components of a single nodal base element on quadrilaterals.
   */
  void
  reinit(PatchLayout<dim, Number> const & layout_in, dealii::FiniteElement<dim> const & fe_dg)
  {
    AssertThrow(dim == 2,
                dealii::ExcMessage("The divergence-free patch level is implemented in 2d only."));
    AssertThrow(fe_dg.n_base_elements() == 1 and fe_dg.n_components() == dim,
                dealii::ExcMessage("The divergence-free patch level requires a velocity "
                                   "element with dim components of a single base element."));

    dealii::FiniteElement<dim> const & fe_base = fe_dg.base_element(0);
    AssertThrow(fe_base.has_support_points() and fe_base.reference_cell().is_hyper_cube(),
                dealii::ExcMessage("The divergence-free patch level requires a nodal element "
                                   "on quadrilaterals."));

    layout   = &layout_in;
    n_copies = layout->n_copies;
    n_dg     = fe_base.n_dofs_per_cell();

    stream.reinit_slots(*layout, fe_dg.degree, fe_base.reference_cell(), 1, true);

    dealii::FiniteElement<dim> const & fe_stream = stream.get_fe();
    n_q                                          = fe_stream.n_dofs_per_cell();

    // position of component c and base index q within the cell's degrees of
    // freedom
    dg_positions.resize(dim * n_dg);
    for(unsigned int j = 0; j < fe_dg.n_dofs_per_cell(); ++j)
    {
      auto const [component, base_index]          = fe_dg.system_to_component_index(j);
      dg_positions[component * n_dg + base_index] = j;
    }

    // reference gradients of the stream functions at the support points
    std::vector<dealii::Point<dim>> const & points = fe_base.get_unit_support_points();
    for(unsigned int e = 0; e < dim; ++e)
    {
      dealii::FullMatrix<double> gradient(n_dg, n_q);
      for(unsigned int q = 0; q < n_dg; ++q)
        for(unsigned int a = 0; a < n_q; ++a)
          gradient(q, a) = fe_stream.shape_grad(a, points[q])[e];
      reference_gradients[e].reinit(gradient);
    }

    setup_curl_factors(fe_base);
  }

  unsigned int
  get_degree() const
  {
    return stream.get_degree();
  }

  void
  initialize_dof_vector(BlockVectorType & vector) const
  {
    stream.initialize_dof_vector(vector);
  }

  PatchSpace<BlockVectorType> const &
  get_space() const
  {
    return stream.get_space();
  }

  /*
   * Slots of the stream functions.
   */
  ContinuousLevel<dim, Number> const &
  get_stream_level() const
  {
    return stream;
  }

  /*
   * dst = C src, writing the copies of all locally owned cells.
   */
  void
  prolongate_to_dg(BlockVectorType & dst, BlockVectorType const & src_level) const
  {
    VectorType const & src = src_level.block(0);
    src.update_ghost_values();

    LocalVector                  psi(n_q), velocity(n_dg);
    std::array<LocalVector, dim> gradient;
    for(auto & g : gradient)
      g.resize(n_dg);

    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
      {
        ContinuousLevel<dim, Number>::gather(src, batch, n_active, i, 0, stream, psi);

        for(unsigned int e = 0; e < dim; ++e)
          reference_gradients[e].vmult(gradient[e].data(), psi.data());

        for(unsigned int c = 0; c < dim; ++c)
        {
          for(unsigned int q = 0; q < n_dg; ++q)
          {
            VectorizedArrayType const * factors = get_curl_factors(batch, q) + c * dim;
            VectorizedArrayType         sum     = factors[0] * gradient[0][q];
            for(unsigned int e = 1; e < dim; ++e)
              sum += factors[e] * gradient[e][q];
            velocity[q] = sum;
          }

          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const cell    = batch * n_lanes + lane;
            Number *           dst_ptr = dst.block(i).begin() + layout->cell_dof_start[cell];
            for(unsigned int q = 0; q < n_dg; ++q)
              dst_ptr[dg_positions[c * n_dg + q]] = velocity[q][lane];
          }
        }
      }
    }

    src.zero_out_ghost_values();
  }

  /*
   * dst += C^T src.
   */
  void
  restrict_from_dg(BlockVectorType & dst_level, BlockVectorType const & src) const
  {
    VectorType & dst = dst_level.block(0);
    dst.zero_out_ghost_values();

    LocalVector                  psi(n_q), psi_e(n_q);
    std::array<LocalVector, dim> velocity, gradient;
    for(unsigned int d = 0; d < dim; ++d)
    {
      velocity[d].resize(n_dg);
      gradient[d].resize(n_dg);
    }

    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
      {
        for(unsigned int c = 0; c < dim; ++c)
        {
          for(unsigned int q = 0; q < n_dg; ++q)
            velocity[c][q] = 0.0;
          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const cell    = batch * n_lanes + lane;
            Number const *     src_ptr = src.block(i).begin() + layout->cell_dof_start[cell];
            for(unsigned int q = 0; q < n_dg; ++q)
              velocity[c][q][lane] = src_ptr[dg_positions[c * n_dg + q]];
          }
        }

        for(unsigned int q = 0; q < n_dg; ++q)
        {
          VectorizedArrayType const * factors = get_curl_factors(batch, q);
          for(unsigned int e = 0; e < dim; ++e)
          {
            VectorizedArrayType sum = factors[e] * velocity[0][q];
            for(unsigned int c = 1; c < dim; ++c)
              sum += factors[c * dim + e] * velocity[c][q];
            gradient[e][q] = sum;
          }
        }

        reference_gradients[0].Tvmult(psi.data(), gradient[0].data());
        for(unsigned int e = 1; e < dim; ++e)
        {
          reference_gradients[e].Tvmult(psi_e.data(), gradient[e].data());
          for(unsigned int a = 0; a < n_q; ++a)
            psi[a] += psi_e[a];
        }

        stream.scatter_add(dst, batch, n_active, i, 0, psi);
      }
    }

    dst.compress(dealii::VectorOperation::add);
  }

private:
  unsigned int
  n_cell_batches() const
  {
    return layout->get_matrix_free().n_cell_batches();
  }

  unsigned int
  n_active_lanes(unsigned int const batch) const
  {
    return layout->get_matrix_free().n_active_entries_per_cell_batch(batch);
  }

  /*
   * Factors K_ce of support point q of the cells of a cell batch, c * dim +
   * e, with u_c = sum_e K_ce d psi / d x_e on the reference cell.
   */
  VectorizedArrayType const *
  get_curl_factors(unsigned int const batch, unsigned int const q) const
  {
    return &curl_factors[(batch * n_dg + q) * dim * dim];
  }

  /*
   * With the inverse Jacobian J^{-1}_ed = d x_e / d x_d (reference
   * coordinates x_e), u_0 = d psi / d x_1 = sum_e J^{-1}_e1 d psi / d x_e
   * and u_1 = -d psi / d x_0 = -sum_e J^{-1}_e0 d psi / d x_e.
   */
  void
  setup_curl_factors(dealii::FiniteElement<dim> const & fe_base)
  {
    auto const & matrix_free = layout->get_matrix_free();
    auto const & tria        = layout->dof_handler_patches.get_triangulation();

    dealii::FEValues<dim> fe_values(*matrix_free.get_mapping_info().mapping,
                                    fe_base,
                                    dealii::Quadrature<dim>(fe_base.get_unit_support_points()),
                                    dealii::update_inverse_jacobians);

    curl_factors.resize_fast(n_cell_batches() * n_dg * dim * dim);
    for(auto & factor : curl_factors)
      factor = 0.0;

    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
      for(unsigned int lane = 0; lane < n_active_lanes(batch); ++lane)
      {
        auto const [tria_level, tria_index] = layout->cell_level_index[batch * n_lanes + lane];
        typename dealii::Triangulation<dim>::cell_iterator const cell(&tria,
                                                                      tria_level,
                                                                      tria_index);
        fe_values.reinit(cell);

        for(unsigned int q = 0; q < n_dg; ++q)
        {
          dealii::DerivativeForm<1, dim, dim> const & inverse_jacobian =
            fe_values.inverse_jacobian(q);
          VectorizedArrayType * factors = &curl_factors[(batch * n_dg + q) * dim * dim];
          for(unsigned int e = 0; e < dim; ++e)
          {
            factors[0 * dim + e][lane] = inverse_jacobian[e][1];
            factors[1 * dim + e][lane] = -inverse_jacobian[e][0];
          }
        }
      }
  }

  PatchLayout<dim, Number> const * layout = nullptr;

  unsigned int n_copies = 0;
  unsigned int n_dg     = 0;
  unsigned int n_q      = 0;

  // scalar slots of the stream functions
  ContinuousLevel<dim, Number> stream;

  std::vector<unsigned int> dg_positions;

  // gradients of the stream functions on the reference cell, one matrix per
  // direction, rows = support points of the discontinuous element
  std::array<BatchMatrix<Number>, dim> reference_gradients;

  // see get_curl_factors()
  LocalVector curl_factors;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_DIVERGENCE_FREE_LEVEL_H_ \
        */
