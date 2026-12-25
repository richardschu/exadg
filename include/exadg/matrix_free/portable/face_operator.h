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

#ifndef EXADG_MATRIX_FREE_PORTABLE_FACE_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_FACE_OPERATOR_H_

// deal.II
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/shape_info.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/portable/face_integrator.h>
#include <exadg/matrix_free/portable/local_operator.h>
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/view.h>

// C/C++
#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Integrals over interior and boundary faces for discontinuous tensor-product elements on
 * hypercubes, evaluated on the device (GPU, or CPU if deal.II is not compiled for a GPU). As in
 * dealii::MatrixFree::loop(), both sides of an interior face are computed at once. The Kernel
 * defines the operation in the quadrature points and needs to provide
 *
 *   // data computed by the integrator before / tested by the integrator after the kernel
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate  = ...;
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate = ...;
 *
 *   // whether get_gradient() / submit_gradient() is used, not only the normal derivative
 *   static constexpr bool face_needs_full_gradients = ...;
 *
 *   template<typename Point>
 *   DEAL_II_HOST_DEVICE void
 *   inner_face(Point const & point_m, Point const & point_p) const;
 *
 *   template<typename Point>
 *   DEAL_II_HOST_DEVICE void
 *   boundary_face(Point const & point_m) const;
 *
 * where Point is FaceIntegrator::Point with the interface of dealii::FEFaceEvaluation. The kernel
 * is copied to the device and may own data there (Kokkos::View), e.g. for each face, see
 * get_face_index(). All data that is requested by the flags has to be submitted.
 */
template<int dim,
         int degree,
         int n_components,
         typename Number,
         typename Kernel,
         int n_q_points_1d = degree + 1>
class FaceOperator : public LocalOperator<Number>
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  typedef FaceIntegrator<dim, degree, n_q_points_1d, n_components, Number> Integrator;

  /**
   * The geometry is copied from `matrix_free`, which may use another number type. The vectors have
   * to use `partitioner`.
   */
  template<typename NumberHost>
  void
  reinit(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
         unsigned int const                          dof_index,
         unsigned int const                          quad_index,
         dealii::Utilities::MPI::Partitioner const & partitioner)
  {
    auto const & fe = matrix_free.get_dof_handler(dof_index).get_fe();
    AssertThrow(fe.n_dofs_per_face(0) == 0 or fe.n_dofs_per_vertex() == 0,
                dealii::ExcMessage("Only implemented for discontinuous elements."));
    AssertThrow(fe.degree == degree and fe.n_components() == n_components,
                dealii::ExcMessage("Finite element does not match."));
    AssertThrow(matrix_free.get_mg_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    this->dof_index  = dof_index;
    this->quad_index = quad_index;

    unsigned int const n_batches =
      matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();

    first_face_of_batch.resize(n_batches + 1);
    first_face_of_batch[0] = 0;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
      first_face_of_batch[batch + 1] =
        first_face_of_batch[batch] + matrix_free.n_active_entries_per_face_batch(batch);

    data.n_inner_faces    = first_face_of_batch[matrix_free.n_inner_face_batches()];
    data.n_boundary_faces = first_face_of_batch.back() - data.n_inner_faces;

    fill_shape_data(matrix_free, fe);
    fill_faces(matrix_free, partitioner);
    update_geometry(matrix_free);
  }

  void
  set_kernel(Kernel const & kernel_in)
  {
    kernel = kernel_in;
  }

  /**
   * Copies the geometry after the mesh has been moved and `matrix_free` has been updated.
   */
  template<typename NumberHost>
  void
  update_geometry(dealii::MatrixFree<dim, NumberHost> const & matrix_free)
  {
    unsigned int const n_faces    = first_face_of_batch.back();
    unsigned int const n_batches  = first_face_of_batch.size() - 1;
    unsigned int const n_inner    = matrix_free.n_inner_face_batches();
    unsigned int const n_q_points = Integrator::n_q_points;

    typedef FaceIntegratorHost<NumberHost> IntegratorHost;
    IntegratorHost                         integrator_m(matrix_free, true, dof_index, quad_index);
    IntegratorHost                         integrator_p(matrix_free, false, dof_index, quad_index);

    auto const is_affine = [&](unsigned int const batch) {
      integrator_m.reinit(batch);
      return integrator_m.get_cell_type() <= dealii::internal::MatrixFreeFunctions::affine;
    };

    auto const offsets     = create_view_host(data.offsets, "offsets", n_faces);
    auto const is_constant = create_view_host(data.is_constant, "is_constant", n_faces);

    std::size_t n_entries = 0;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      bool const constant = is_affine(batch);
      for(unsigned int f = first_face_of_batch[batch]; f < first_face_of_batch[batch + 1]; ++f)
      {
        offsets(f)     = n_entries;
        is_constant(f) = constant;
        n_entries += constant ? 1 : n_q_points;
      }
    }
    AssertThrow(n_entries < std::numeric_limits<unsigned int>::max(),
                dealii::ExcMessage("Too many quadrature points for one device."));

    auto const J             = create_view_host(data.J, "J", n_entries);
    auto const normal_vector = create_view_host(data.normal_vector, "normal_vector", n_entries);
    auto const normal_times_jacobian =
      create_view_host(data.normal_times_jacobian, "normal_times_jacobian", n_entries);
    auto const inverse_jacobian =
      create_view_host(data.inverse_jacobian,
                       "inverse_jacobian",
                       Kernel::face_needs_full_gradients ? n_entries : 0);

    auto const & weights = matrix_free.get_quadrature(quad_index).get_tensor_basis()[0];

    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const first_face = first_face_of_batch[batch];
      unsigned int const n_lanes    = first_face_of_batch[batch + 1] - first_face;

      integrator_m.reinit(batch);
      if(batch < n_inner)
        integrator_p.reinit(batch);

      for(unsigned int q = 0; q < (is_constant(first_face) ? 1 : n_q_points); ++q)
      {
        NumberHost weight = weights.weight(q % n_q_points_1d);
        if constexpr(dim == 3)
          weight *= weights.weight(q / n_q_points_1d);

        auto const JxW    = integrator_m.JxW(q);
        auto const normal = integrator_m.normal_vector(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          J(offsets(first_face + v) + q) = JxW[v] / weight;
          for(unsigned int d = 0; d < dim; ++d)
            normal_vector(offsets(first_face + v) + q, d) = normal[d][v];
        }

        for(unsigned int side = 0; side < (batch < n_inner ? 2 : 1); ++side)
        {
          auto const jacobian = (side == 0 ? integrator_m : integrator_p).inverse_jacobian(q);

          for(unsigned int e = 0; e < dim; ++e)
          {
            dealii::VectorizedArray<NumberHost> product = 0.0;
            for(unsigned int d = 0; d < dim; ++d)
              product += normal[d] * jacobian[d][e];

            for(unsigned int v = 0; v < n_lanes; ++v)
            {
              unsigned int const index = offsets(first_face + v) + q;

              normal_times_jacobian(index, side, e) = product[v];
              if constexpr(Kernel::face_needs_full_gradients)
                for(unsigned int d = 0; d < dim; ++d)
                  inverse_jacobian(index, side, d, e) = jacobian[d][e][v];
            }
          }
        }
      }
    }

    Kokkos::deep_copy(data.offsets, offsets);
    Kokkos::deep_copy(data.is_constant, is_constant);
    Kokkos::deep_copy(data.J, J);
    Kokkos::deep_copy(data.normal_vector, normal_vector);
    Kokkos::deep_copy(data.normal_times_jacobian, normal_times_jacobian);
    Kokkos::deep_copy(data.inverse_jacobian, inverse_jacobian);
  }

  /**
   * Index of a face on the device for entry `v` of a face batch on the CPU.
   */
  unsigned int
  get_face_index(unsigned int const face_batch, unsigned int const v) const
  {
    return first_face_of_batch[face_batch] + v;
  }

  unsigned int
  n_inner_faces() const
  {
    return data.n_inner_faces;
  }

  unsigned int
  n_faces() const
  {
    return data.n_inner_faces + data.n_boundary_faces;
  }

  void
  vmult_add(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const final
  {
    loop<true>(dst, src);
    loop<false>(dst, src);
    Kokkos::fence();
  }

private:
  template<typename NumberHost>
  using FaceIntegratorHost = ::FaceIntegrator<dim, n_components, NumberHost>;

  template<bool inner_faces>
  struct FaceLoop
  {
    typedef typename Integrator::TeamMember TeamMember;

    DEAL_II_HOST_DEVICE void
    operator()(TeamMember const & team_member) const
    {
      unsigned int const begin   = first_face + team_member.league_rank() * max_faces;
      unsigned int const n_faces = Kokkos::min(max_faces, end_face - begin);

      Integrator const integrator_m(data, team_member, begin, n_faces, max_faces, 0);
      integrator_m.template gather_evaluate<Kernel::face_evaluate>(src);

      auto const for_each_point = [&](auto const & function) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_faces * Integrator::n_q_points),
                             [&](int const i) {
                               function(static_cast<unsigned int>(i) / Integrator::n_q_points,
                                        static_cast<unsigned int>(i) % Integrator::n_q_points);
                             });
        team_member.team_barrier();
      };

      if constexpr(inner_faces)
      {
        Integrator const integrator_p(data, team_member, begin, n_faces, max_faces, 1);
        integrator_p.template gather_evaluate<Kernel::face_evaluate>(src);

        for_each_point([&](unsigned int const face, unsigned int const q) {
          kernel.inner_face(integrator_m.get_point(face, q), integrator_p.get_point(face, q));
        });

        integrator_p.template integrate_scatter<Kernel::face_integrate>(dst);
      }
      else
      {
        for_each_point([&](unsigned int const face, unsigned int const q) {
          kernel.boundary_face(integrator_m.get_point(face, q));
        });
      }

      integrator_m.template integrate_scatter<Kernel::face_integrate>(dst);
    }

    FaceData<dim, Number> data;
    Kernel                kernel;

    unsigned int first_face, end_face, max_faces;

    Number const * src;
    Number *       dst;
  };

  template<bool inner_faces>
  void
  loop(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const
  {
    typedef Kokkos::TeamPolicy<ExecutionSpace> TeamPolicy;

    unsigned int const first = inner_faces ? 0 : data.n_inner_faces;
    unsigned int const end   = inner_faces ? data.n_inner_faces : n_faces();
    if(first == end)
      return;

    // one thread per quadrature point
    unsigned int const max_faces =
      Batched::default_batch_size(Integrator::n_q_points, n_components == 1 ? 64 : 1);

    FaceLoop<inner_faces> const functor{
      data, kernel, first, end, max_faces, src.get_values(), dst.get_values()};

    unsigned int const league_size = (end - first + max_faces - 1) / max_faces;
    auto const         scratch_size =
      Kokkos::PerTeam((inner_faces ? 2 : 1) * Integrator::scratch_size(max_faces));

    TeamPolicy probe(league_size, Kokkos::AUTO);
    probe.set_scratch_size(0, scratch_size);
    int const team_size = std::min<int>(probe.team_size_max(functor, Kokkos::ParallelForTag()),
                                        max_faces * Integrator::n_q_points);

    TeamPolicy policy(league_size, team_size);
    policy.set_scratch_size(0, scratch_size);

    Kokkos::parallel_for("ExaDG::Portable::FaceOperator", policy, functor);
  }

  template<typename NumberHost>
  void
  fill_shape_data(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                  dealii::FiniteElement<dim> const &          fe)
  {
    dealii::Quadrature<1> const quadrature =
      matrix_free.get_quadrature(quad_index).get_tensor_basis()[0];
    AssertThrow(quadrature.size() == n_q_points_1d,
                dealii::ExcMessage("Number of quadrature points does not match."));

    dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> const shape_info(quadrature, fe);
    auto const & shape_data = shape_info.data.front();

    // The degrees of freedom of a cell are accessed by their position.
    for(unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
      AssertThrow(shape_info.lexicographic_numbering[i] == i,
                  dealii::ExcMessage("The numbering of this element is not implemented."));

    unsigned int constexpr n = Integrator::n_dofs_1d * n_q_points_1d;

    auto const shape_values    = create_view_host(data.shape_values, "shape_values", 3, n);
    auto const shape_gradients = create_view_host(data.shape_gradients, "shape_gradients", 3, n);
    for(unsigned int i = 0; i < n; ++i)
    {
      shape_values(0, i)    = shape_data.shape_values[i];
      shape_gradients(0, i) = shape_data.shape_gradients[i];
      for(unsigned int s = 0; s < 2; ++s)
      {
        shape_values(1 + s, i)    = shape_data.values_within_subface[s][i];
        shape_gradients(1 + s, i) = shape_data.gradients_within_subface[s][i];
      }
    }
    Kokkos::deep_copy(data.shape_values, shape_values);
    Kokkos::deep_copy(data.shape_gradients, shape_gradients);

    auto const face_values =
      create_view_host(data.face_values, "face_values", 2, Integrator::n_dofs_1d);
    auto const face_gradients =
      create_view_host(data.face_gradients, "face_gradients", 2, Integrator::n_dofs_1d);
    for(unsigned int end = 0; end < 2; ++end)
      for(unsigned int i = 0; i < Integrator::n_dofs_1d; ++i)
      {
        face_values(end, i)    = shape_data.shape_data_on_face[end][i];
        face_gradients(end, i) = shape_data.shape_data_on_face[end][Integrator::n_dofs_1d + i];
      }
    Kokkos::deep_copy(data.face_values, face_values);
    Kokkos::deep_copy(data.face_gradients, face_gradients);

    auto const weights = create_view_host(data.weights, "weights", Integrator::n_q_points);
    auto const orientations =
      create_view_host(data.orientations, "orientations", 8, Integrator::n_q_points);
    for(unsigned int q = 0; q < Integrator::n_q_points; ++q)
    {
      weights(q) = quadrature.weight(q % n_q_points_1d) *
                   (dim == 3 ? quadrature.weight(q / n_q_points_1d) : 1.0);
      for(unsigned int o = 0; o < 8; ++o)
        orientations(o, q) = o < shape_info.face_orientations_quad.size(0) ?
                               shape_info.face_orientations_quad(o, q) :
                               q;
    }
    Kokkos::deep_copy(data.weights, weights);
    Kokkos::deep_copy(data.orientations, orientations);
  }

  template<typename NumberHost>
  void
  fill_faces(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
             dealii::Utilities::MPI::Partitioner const & partitioner)
  {
    unsigned int const n_faces = first_face_of_batch.back();

    auto const first_dof   = create_view_host(data.first_dof, "first_dof", n_faces);
    auto const face_no     = create_view_host(data.face_no, "face_no", n_faces);
    auto const orientation = create_view_host(data.orientation, "orientation", n_faces);
    auto const interval    = create_view_host(data.interval, "interval", n_faces);

    unsigned int const n_dofs_per_cell = n_components * Integrator::n_dofs;

    std::vector<dealii::types::global_dof_index> dof_indices(n_dofs_per_cell);

    for(unsigned int batch = 0; batch + 1 < first_face_of_batch.size(); ++batch)
    {
      auto const & info     = matrix_free.get_face_info(batch);
      bool const   is_inner = batch < matrix_free.n_inner_face_batches();

      for(unsigned int f = first_face_of_batch[batch]; f < first_face_of_batch[batch + 1]; ++f)
      {
        for(unsigned int side = 0; side < 2; ++side)
        {
          first_dof(f, side)   = 0;
          face_no(f, side)     = 0;
          orientation(f, side) = 0;
          interval(f, side)    = 0;
        }

        for(unsigned int side = 0; side < (is_inner ? 2 : 1); ++side)
        {
          auto const cell =
            matrix_free
              .get_face_iterator(batch, f - first_face_of_batch[batch], side == 0, dof_index)
              .first;
          cell->get_dof_indices(dof_indices);

          first_dof(f, side) = partitioner.global_to_local(dof_indices[0]);
          for(unsigned int i = 0; i < n_dofs_per_cell; ++i)
            AssertThrow(partitioner.global_to_local(dof_indices[i]) == first_dof(f, side) + i,
                        dealii::ExcMessage("The degrees of freedom of a cell need to be numbered "
                                           "consecutively."));

          face_no(f, side)     = side == 0 ? info.interior_face_no : info.exterior_face_no;
          orientation(f, side) = (info.face_orientation >> (side == 0 ? 3 : 0)) & 7;
        }

        if(is_inner and info.subface_index < dealii::GeometryInfo<dim>::max_children_per_cell)
        {
          interval(f, 0) = 1 + info.subface_index % 2;
          interval(f, 1) = dim == 3 ? 1 + info.subface_index / 2 : 0;
        }
      }
    }

    Kokkos::deep_copy(data.first_dof, first_dof);
    Kokkos::deep_copy(data.face_no, face_no);
    Kokkos::deep_copy(data.orientation, orientation);
    Kokkos::deep_copy(data.interval, interval);
  }

  unsigned int dof_index  = 0;
  unsigned int quad_index = 0;

  // index of the first face of each batch of faces on the CPU
  std::vector<unsigned int> first_face_of_batch;

  FaceData<dim, Number> data;

  Kernel kernel;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_FACE_OPERATOR_H_ */
