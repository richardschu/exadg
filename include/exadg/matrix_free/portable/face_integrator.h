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

#ifndef EXADG_MATRIX_FREE_PORTABLE_FACE_INTEGRATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_FACE_INTEGRATOR_H_

// deal.II
#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>
#include <deal.II/matrix_free/evaluation_flags.h>

// ExaDG
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <type_traits>

namespace ExaDG
{
namespace Portable
{
/**
 * Data on the device for the integrals over the faces of discontinuous tensor-product elements on
 * hypercubes, see FaceOperator. The conventions are those of dealii::FEFaceEvaluation: the interior
 * side (0) and the exterior side (1) of a face use the same normal vector, and the exterior cell
 * may be coarser than the interior one. On a face with normal direction d, the coordinates are
 * ordered as (d + 1, d + 2, d) modulo dim, i.e. the last derivative is the one in normal direction.
 */
template<int dim, typename Number>
struct FaceData
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  // interior faces come first
  unsigned int n_inner_faces    = 0;
  unsigned int n_boundary_faces = 0;

  // face, side
  Kokkos::View<unsigned int * [2], MemorySpace>  first_dof;
  Kokkos::View<unsigned char * [2], MemorySpace> face_no;
  Kokkos::View<unsigned char * [2], MemorySpace> orientation;

  // Interval of the one-dimensional shape functions in the two tangential directions: 0 for the
  // whole face, and 1 or 2 for the halves on the coarse side of a face with hanging nodes.
  Kokkos::View<unsigned char * [2], MemorySpace> interval;

  // The geometry is constant for affine cells, and is stored for every quadrature point otherwise.
  Kokkos::View<unsigned int *, MemorySpace> offsets;
  Kokkos::View<bool *, MemorySpace>         is_constant;

  // determinant of the Jacobian of the face, without the quadrature weight
  Kokkos::View<Number *, MemorySpace> J;
  // normal vector of the interior side
  Kokkos::View<Number * [dim], MemorySpace> normal_vector;
  // Transposed inverse Jacobian applied to the normal vector (index, side, derivative)
  Kokkos::View<Number * [2][dim], MemorySpace> normal_times_jacobian;
  // Transposed inverse Jacobian (index, side, direction, derivative), empty if not needed
  Kokkos::View<Number * [2][dim][dim], MemorySpace> inverse_jacobian;

  Kokkos::View<Number *, MemorySpace> weights;

  // One-dimensional shape functions and derivatives (interval, dof * n_q_points_1d + q)
  Kokkos::View<Number **, MemorySpace> shape_values, shape_gradients;
  // Same on the left and right end of the unit interval (end, dof)
  Kokkos::View<Number **, MemorySpace> face_values, face_gradients;
  // Whether only the nodes on a face contribute to the values on this face
  bool is_nodal = false;
  // position of a quadrature point for the orientation of the face
  Kokkos::View<unsigned int **, MemorySpace> orientations;
};

/**
 * Evaluates and integrates the solution on one side of the faces of a team. The functions of this
 * class have to be called by all threads of the team. In the quadrature points, the class has the
 * interface of dealii::FEFaceEvaluation, see get_point().
 */
template<int dim, int degree, int n_q_points_1d, int n_components, typename Number>
class FaceIntegrator
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space::execution_space ExecutionSpace;
  typedef Kokkos::TeamPolicy<ExecutionSpace>::member_type             TeamMember;

  static constexpr unsigned int n_dofs_1d  = degree + 1;
  static constexpr unsigned int n_dofs     = dealii::Utilities::pow(n_dofs_1d, dim);
  static constexpr unsigned int n_q_points = dealii::Utilities::pow(n_q_points_1d, dim - 1);

  typedef std::conditional_t<n_components == 1, Number, dealii::Tensor<1, n_components, Number>>
    value_type;
  typedef std::conditional_t<n_components == 1,
                             dealii::Tensor<1, dim, Number>,
                             dealii::Tensor<1, n_components, dealii::Tensor<1, dim, Number>>>
    gradient_type;

  /**
   * Access to the data in one quadrature point.
   */
  class Point
  {
  public:
    DEAL_II_HOST_DEVICE
    Point(FaceIntegrator const & integrator, unsigned int const face_in_team, unsigned int const q)
      : integrator(integrator),
        face(integrator.first_face + face_in_team),
        q(q),
        index(integrator.data.offsets(face) + (integrator.data.is_constant(face) ? 0 : q)),
        begin(face_in_team * n_components * n_q_points + q)
    {
    }

    DEAL_II_HOST_DEVICE unsigned int
    get_face() const
    {
      return face;
    }

    DEAL_II_HOST_DEVICE unsigned int
    get_q() const
    {
      return q;
    }

    DEAL_II_HOST_DEVICE Number
    JxW() const
    {
      return integrator.data.J(index) * integrator.data.weights(q);
    }

    DEAL_II_HOST_DEVICE dealii::Tensor<1, dim, Number>
                        normal_vector() const
    {
      dealii::Tensor<1, dim, Number> result;
      for(unsigned int d = 0; d < dim; ++d)
        result[d] = integrator.data.normal_vector(index, d);
      return result;
    }

    DEAL_II_HOST_DEVICE value_type
    get_value() const
    {
      value_type result;
      for(unsigned int c = 0; c < n_components; ++c)
        entry(result, c) = value(c);
      return result;
    }

    DEAL_II_HOST_DEVICE value_type
    get_normal_derivative() const
    {
      value_type result;
      for(unsigned int c = 0; c < n_components; ++c)
      {
        Number sum = 0.0;
        for(unsigned int e = 0; e < dim; ++e)
          sum += integrator.data.normal_times_jacobian(index, integrator.side, e) * gradient(c, e);
        entry(result, c) = sum;
      }
      return result;
    }

    DEAL_II_HOST_DEVICE gradient_type
    get_gradient() const
    {
      gradient_type result;
      for(unsigned int c = 0; c < n_components; ++c)
        for(unsigned int d = 0; d < dim; ++d)
        {
          Number sum = 0.0;
          for(unsigned int e = 0; e < dim; ++e)
            sum += integrator.data.inverse_jacobian(index, integrator.side, d, e) * gradient(c, e);
          entry(result, c, d) = sum;
        }
      return result;
    }

    DEAL_II_HOST_DEVICE void
    submit_value(value_type const & submitted) const
    {
      Number const factor = JxW();
      for(unsigned int c = 0; c < n_components; ++c)
        value(c) = entry(submitted, c) * factor;
    }

    DEAL_II_HOST_DEVICE void
    submit_normal_derivative(value_type const & submitted) const
    {
      Number const factor = JxW();
      for(unsigned int c = 0; c < n_components; ++c)
        for(unsigned int e = 0; e < dim; ++e)
          gradient(c, e) = entry(submitted, c) * factor *
                           integrator.data.normal_times_jacobian(index, integrator.side, e);
    }

    DEAL_II_HOST_DEVICE void
    submit_gradient(gradient_type const & submitted) const
    {
      Number const factor = JxW();
      for(unsigned int c = 0; c < n_components; ++c)
        for(unsigned int e = 0; e < dim; ++e)
        {
          Number sum = 0.0;
          for(unsigned int d = 0; d < dim; ++d)
            sum += integrator.data.inverse_jacobian(index, integrator.side, d, e) *
                   entry(submitted, c, d);
          gradient(c, e) = sum * factor;
        }
    }

  private:
    template<typename T>
    static DEAL_II_HOST_DEVICE auto &
    entry(T & tensor, unsigned int const c)
    {
      if constexpr(n_components == 1)
        return tensor;
      else
        return tensor[c];
    }

    template<typename T>
    static DEAL_II_HOST_DEVICE auto &
    entry(T & tensor, unsigned int const c, unsigned int const d)
    {
      if constexpr(n_components == 1)
        return tensor[d];
      else
        return tensor[c][d];
    }

    DEAL_II_HOST_DEVICE Number &
                        value(unsigned int const c) const
    {
      return integrator.values[begin + c * n_q_points];
    }

    DEAL_II_HOST_DEVICE Number &
                        gradient(unsigned int const c, unsigned int const e) const
    {
      return integrator.gradients[(begin + c * n_q_points) * dim + e];
    }

    FaceIntegrator const & integrator;

    unsigned int const face, q, index, begin;
  };

  /**
   * Number of bytes of the scratch memory of a team for one integrator.
   */
  static std::size_t
  scratch_size(unsigned int const n_faces)
  {
    return n_entries_per_component * n_components * n_faces * sizeof(Number) + 64;
  }

  DEAL_II_HOST_DEVICE
  FaceIntegrator(FaceData<dim, Number> const & data,
                 TeamMember const &            team_member,
                 unsigned int const            first_face,
                 unsigned int const            n_faces,
                 unsigned int const            max_faces,
                 unsigned int const            side)
    : data(data), team_member(team_member), first_face(first_face), n_faces(n_faces), side(side)
  {
    unsigned int const n = n_components * max_faces;

    values = static_cast<Number *>(
      team_member.team_scratch(0).get_shmem_aligned(n_entries_per_component * n * sizeof(Number),
                                                    alignof(Number)));
    gradients   = values + n * n_q_points;
    line_values = gradients + n * n_q_points * dim;
    face_values = line_values + n * n_line_points * 3;
  }

  DEAL_II_HOST_DEVICE Point
  get_point(unsigned int const face_in_team, unsigned int const q) const
  {
    return Point(*this, face_in_team, q);
  }

  /**
   * Reads the degrees of freedom of the cells and computes the values and derivatives in the
   * quadrature points.
   */
  template<dealii::EvaluationFlags::EvaluationFlags flags>
  DEAL_II_HOST_DEVICE void
  gather_evaluate(Number const * src) const
  {
    bool constexpr with_gradients = flags & dealii::EvaluationFlags::gradients;

    // interpolate to the nodes on the face
    for_each(n_face_dofs, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const face = first_face + f;

      unsigned int       stride;
      unsigned int const first = get_first_dof_of_line(face, c, i, stride);
      unsigned int const end   = data.face_no(face, side) % 2;

      Number value = 0.0, derivative = 0.0;
      if(not(with_gradients) and data.is_nodal)
        value = src[first + end * (n_dofs_1d - 1) * stride];
      else
        for(unsigned int k = 0; k < n_dofs_1d; ++k)
        {
          Number const dof = src[first + k * stride];
          value += data.face_values(end, k) * dof;
          if constexpr(with_gradients)
            derivative += data.face_gradients(end, k) * dof;
        }
      Number * const out = face_values + (f * n_components + c) * n_face_dofs * 2;
      out[i]             = value;
      if constexpr(with_gradients)
        out[n_face_dofs + i] = derivative;
    });

    // first tangential direction
    for_each(n_line_points, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const interval = get_interval(first_face + f, 0);
      unsigned int const q        = i % n_q_points_1d;
      Number const *     in =
        face_values + (f * n_components + c) * n_face_dofs * 2 + (i / n_q_points_1d) * n_dofs_1d;

      Number value = 0.0, derivative = 0.0, normal_derivative = 0.0;
      for(unsigned int k = 0; k < n_dofs_1d; ++k)
      {
        Number const shape = data.shape_values(interval, k * n_q_points_1d + q);
        value += shape * in[k];
        if constexpr(with_gradients)
        {
          derivative += data.shape_gradients(interval, k * n_q_points_1d + q) * in[k];
          normal_derivative += shape * in[n_face_dofs + k];
        }
      }
      Number * const out = line_values + ((f * n_components + c) * n_line_points + i) * 3;
      out[0]             = value;
      if constexpr(with_gradients)
      {
        out[1] = derivative;
        out[2] = normal_derivative;
      }
    });

    // second tangential direction
    for_each(n_q_points, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const face  = first_face + f;
      unsigned int const begin = f * n_components + c;
      unsigned int const q =
        begin * n_q_points + data.orientations(data.orientation(face, side), i);
      Number const * in = line_values + begin * n_line_points * 3;

      if constexpr(dim == 2)
      {
        values[q] = in[i * 3];
        if constexpr(with_gradients)
        {
          gradients[q * dim]     = in[i * 3 + 1];
          gradients[q * dim + 1] = in[i * 3 + 2];
        }
      }
      else
      {
        unsigned int const interval = get_interval(face, 1);
        unsigned int const q_0 = i % n_q_points_1d, q_1 = i / n_q_points_1d;

        Number value = 0.0, derivative_0 = 0.0, derivative_1 = 0.0, normal_derivative = 0.0;
        for(unsigned int k = 0; k < n_dofs_1d; ++k)
        {
          Number const   shape = data.shape_values(interval, k * n_q_points_1d + q_1);
          Number const * line  = in + (k * n_q_points_1d + q_0) * 3;
          value += shape * line[0];
          if constexpr(with_gradients)
          {
            derivative_0 += shape * line[1];
            derivative_1 += data.shape_gradients(interval, k * n_q_points_1d + q_1) * line[0];
            normal_derivative += shape * line[2];
          }
        }
        values[q] = value;
        if constexpr(with_gradients)
        {
          gradients[q * dim]     = derivative_0;
          gradients[q * dim + 1] = derivative_1;
          gradients[q * dim + 2] = normal_derivative;
        }
      }
    });
  }

  /**
   * Tests by the shape functions and adds the result to the global vector.
   */
  template<dealii::EvaluationFlags::EvaluationFlags flags>
  DEAL_II_HOST_DEVICE void
  integrate_scatter(Number * dst) const
  {
    bool constexpr with_gradients = flags & dealii::EvaluationFlags::gradients;

    // second tangential direction
    for_each(n_line_points, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const face        = first_face + f;
      unsigned int const begin       = f * n_components + c;
      unsigned int const orientation = data.orientation(face, side);
      Number * const     out         = line_values + (begin * n_line_points + i) * 3;

      if constexpr(dim == 2)
      {
        unsigned int const q = begin * n_q_points + data.orientations(orientation, i);

        out[0] = values[q];
        if constexpr(with_gradients)
        {
          out[1] = gradients[q * dim];
          out[2] = gradients[q * dim + 1];
        }
      }
      else
      {
        unsigned int const interval = get_interval(face, 1);
        unsigned int const q_0 = i % n_q_points_1d, k = i / n_q_points_1d;

        Number value = 0.0, derivative_0 = 0.0, normal_derivative = 0.0;
        for(unsigned int q_1 = 0; q_1 < n_q_points_1d; ++q_1)
        {
          unsigned int const q =
            begin * n_q_points + data.orientations(orientation, q_1 * n_q_points_1d + q_0);

          Number const shape = data.shape_values(interval, k * n_q_points_1d + q_1);
          value += shape * values[q];
          if constexpr(with_gradients)
          {
            value +=
              data.shape_gradients(interval, k * n_q_points_1d + q_1) * gradients[q * dim + 1];
            derivative_0 += shape * gradients[q * dim];
            normal_derivative += shape * gradients[q * dim + 2];
          }
        }
        out[0] = value;
        if constexpr(with_gradients)
        {
          out[1] = derivative_0;
          out[2] = normal_derivative;
        }
      }
    });

    // first tangential direction
    for_each(n_face_dofs, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const interval = get_interval(first_face + f, 0);
      unsigned int const begin    = f * n_components + c;
      unsigned int const k        = i % n_dofs_1d;
      Number const *     in =
        line_values + (begin * n_line_points + (i / n_dofs_1d) * n_q_points_1d) * 3;

      Number value = 0.0, normal_derivative = 0.0;
      for(unsigned int q = 0; q < n_q_points_1d; ++q)
      {
        Number const shape = data.shape_values(interval, k * n_q_points_1d + q);
        value += shape * in[q * 3];
        if constexpr(with_gradients)
        {
          value += data.shape_gradients(interval, k * n_q_points_1d + q) * in[q * 3 + 1];
          normal_derivative += shape * in[q * 3 + 2];
        }
      }
      Number * const out = face_values + begin * n_face_dofs * 2;
      out[i]             = value;
      if constexpr(with_gradients)
        out[n_face_dofs + i] = normal_derivative;
    });

    // expand to the cell
    for_each(n_face_dofs, [&](unsigned int const f, unsigned int const c, unsigned int const i) {
      unsigned int const face = first_face + f;

      unsigned int       stride;
      unsigned int const first = get_first_dof_of_line(face, c, i, stride);
      unsigned int const end   = data.face_no(face, side) % 2;

      Number const * in = face_values + (f * n_components + c) * n_face_dofs * 2;
      for(unsigned int k = 0; k < n_dofs_1d; ++k)
      {
        Number sum = data.face_values(end, k) * in[i];
        if constexpr(with_gradients)
          sum += data.face_gradients(end, k) * in[n_face_dofs + i];
        // the shape functions of all but one node vanish on the face
        if(sum != Number(0.0))
          Kokkos::atomic_add(&dst[first + k * stride], sum);
      }
    });
  }

  FaceData<dim, Number> const & data;
  TeamMember const &            team_member;

  unsigned int const first_face, n_faces, side;

private:
  static constexpr unsigned int n_face_dofs   = dealii::Utilities::pow(n_dofs_1d, dim - 1);
  static constexpr unsigned int n_line_points = n_face_dofs / n_dofs_1d * n_q_points_1d;

  static constexpr unsigned int n_entries_per_component =
    (dim + 1) * n_q_points + 3 * n_line_points + 2 * n_face_dofs;

  // The class Point has access to the arrays.
  friend class Point;

  /**
   * Calls `function(face, component, i)` for `i < n` in parallel.
   */
  template<typename Function>
  DEAL_II_HOST_DEVICE void
  for_each(unsigned int const n, Function const & function) const
  {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_faces * n_components * n),
                         [&](int const index) {
                           unsigned int const i = static_cast<unsigned int>(index);
                           function(i / (n_components * n), (i / n) % n_components, i % n);
                         });
    team_member.team_barrier();
  }

  DEAL_II_HOST_DEVICE unsigned int
  get_interval(unsigned int const face, unsigned int const direction) const
  {
    // the interior cell is never the coarse one
    return side == 0 ? 0 : data.interval(face, direction);
  }

  /**
   * Line of degrees of freedom of the cell normal to the face through node i of the face.
   */
  DEAL_II_HOST_DEVICE unsigned int
  get_first_dof_of_line(unsigned int const face,
                        unsigned int const c,
                        unsigned int const i,
                        unsigned int &     stride) const
  {
    unsigned int const direction = data.face_no(face, side) / 2;

    unsigned int strides[3] = {1, n_dofs_1d, n_dofs_1d * n_dofs_1d};
    stride                  = strides[direction];

    unsigned int result = data.first_dof(face, side) + c * n_dofs;
    result += (i % n_dofs_1d) * strides[(direction + 1) % dim];
    if constexpr(dim == 3)
      result += (i / n_dofs_1d) * strides[(direction + 2) % dim];
    return result;
  }

  // Arrays shared by the team. The index of the face runs slowest, followed by the component.
  Number * values;
  Number * gradients;
  Number * line_values;
  Number * face_values;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_FACE_INTEGRATOR_H_ */
