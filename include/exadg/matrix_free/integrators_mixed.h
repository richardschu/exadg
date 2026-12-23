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

#ifndef EXADG_MATRIX_FREE_INTEGRATORS_MIXED_H_
#define EXADG_MATRIX_FREE_INTEGRATORS_MIXED_H_

// C/C++
#include <map>
#include <memory>
#include <utility>

// ExaDG
#include <exadg/matrix_free/integrators.h>

namespace ExaDG
{
/**
 * Cell integrator for use as a member of a class, where the range of cells to
 * be visited is not known at construction. It holds one CellIntegrator per type
 * of cell and selects the one that belongs to the given cell in reinit().
 */
template<int dim, int n_components, typename Number>
class CellIntegratorMixed
{
public:
  typedef CellIntegrator<dim, n_components, Number> Integrator;

  CellIntegratorMixed(dealii::MatrixFree<dim, Number> const & matrix_free,
                      unsigned int const                      dof_index,
                      unsigned int const                      quad_index,
                      unsigned int const                      first_component = 0)
    : matrix_free(&matrix_free),
      dof_index(dof_index),
      quad_index(quad_index),
      first_component(first_component),
      is_mixed(matrix_free.get_dof_handler(dof_index).get_fe_collection().size() > 1)
  {
    if(not is_mixed)
    {
      integrators[0] =
        std::make_unique<Integrator>(matrix_free, dof_index, quad_index, first_component);
      active = integrators[0].get();
    }
  }

  void
  reinit(unsigned int const cell)
  {
    if(is_mixed)
    {
      std::pair<unsigned int, unsigned int> const range = {cell, cell + 1};

      std::unique_ptr<Integrator> & integrator =
        integrators[matrix_free->get_cell_active_fe_index(range, dof_index)];
      if(integrator == nullptr)
        integrator =
          std::make_unique<Integrator>(*matrix_free, range, dof_index, quad_index, first_component);
      active = integrator.get();
    }

    active->reinit(cell);
  }

  /**
   * The integrator that belongs to the cell passed to reinit().
   */
  Integrator &
  get() const
  {
    return *active;
  }

  template<typename... Args>
  void
  gather_evaluate(Args &&... args)
  {
    active->gather_evaluate(std::forward<Args>(args)...);
  }

  template<typename... Args>
  void
  integrate_scatter(Args &&... args)
  {
    active->integrate_scatter(std::forward<Args>(args)...);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_value(unsigned int const q) const
  {
    return active->get_value(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_gradient(unsigned int const q) const
  {
    return active->get_gradient(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    quadrature_point(unsigned int const q) const
  {
    return active->quadrature_point(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_divergence(unsigned int const q) const
  {
    return active->get_divergence(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_hessian(unsigned int const q) const
  {
    return active->get_hessian(q);
  }

  template<typename Value>
  inline DEAL_II_ALWAYS_INLINE //
    void
    submit_value(Value const & value, unsigned int const q)
  {
    active->submit_value(value, q);
  }

  template<typename Value>
  inline DEAL_II_ALWAYS_INLINE //
    void
    submit_gradient(Value const & value, unsigned int const q)
  {
    active->submit_gradient(value, q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_laplacian(unsigned int const q) const
  {
    return active->get_laplacian(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    JxW(unsigned int const q) const
  {
    return active->JxW(q);
  }

private:
  dealii::MatrixFree<dim, Number> const * matrix_free;

  unsigned int dof_index;
  unsigned int quad_index;
  unsigned int first_component;

  bool is_mixed;

  // integrators indexed by the FE index of the cell
  std::map<unsigned int, std::unique_ptr<Integrator>> integrators;

  Integrator * active = nullptr;
};

/**
 * Same as above for faces. There is one FaceIntegrator per type of cell on the
 * respective side of the face and per type of face.
 */
template<int dim, int n_components, typename Number>
class FaceIntegratorMixed
{
public:
  typedef FaceIntegrator<dim, n_components, Number> Integrator;

  FaceIntegratorMixed(dealii::MatrixFree<dim, Number> const & matrix_free,
                      bool const                              is_interior_face,
                      unsigned int const                      dof_index,
                      unsigned int const                      quad_index,
                      unsigned int const                      first_component = 0)
    : matrix_free(&matrix_free),
      is_interior_face(is_interior_face),
      dof_index(dof_index),
      quad_index(quad_index),
      first_component(first_component),
      is_mixed(matrix_free.get_dof_handler(dof_index).get_fe_collection().size() > 1)
  {
    if(not is_mixed)
    {
      integrators[{0, 0}] = std::make_unique<Integrator>(
        matrix_free, is_interior_face, dof_index, quad_index, first_component);
      active = integrators[{0, 0}].get();
    }
  }

  void
  reinit(unsigned int const face)
  {
    if(is_mixed)
    {
      std::pair<unsigned int, unsigned int> const range = {face, face + 1};

      std::unique_ptr<Integrator> & integrator =
        integrators[{matrix_free->get_face_active_fe_index(range, is_interior_face, dof_index),
                     (unsigned int)matrix_free->get_face_info(face).face_type}];
      if(integrator == nullptr)
        integrator = std::make_unique<Integrator>(
          *matrix_free, range, is_interior_face, dof_index, quad_index, first_component);
      active = integrator.get();
    }

    active->reinit(face);
  }

  /**
   * Cell-based face loops are not available for meshes with several types of
   * cells.
   */
  void
  reinit(unsigned int const cell, unsigned int const face)
  {
    Assert(not is_mixed, dealii::ExcNotImplemented());
    active->reinit(cell, face);
  }

  /**
   * The integrator that belongs to the face passed to reinit().
   */
  Integrator &
  get() const
  {
    return *active;
  }

  template<typename... Args>
  void
  gather_evaluate(Args &&... args)
  {
    active->gather_evaluate(std::forward<Args>(args)...);
  }

  template<typename... Args>
  void
  integrate_scatter(Args &&... args)
  {
    active->integrate_scatter(std::forward<Args>(args)...);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_value(unsigned int const q) const
  {
    return active->get_value(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    get_gradient(unsigned int const q) const
  {
    return active->get_gradient(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    quadrature_point(unsigned int const q) const
  {
    return active->quadrature_point(q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    normal_vector(unsigned int const q) const
  {
    return active->normal_vector(q);
  }

  template<typename Value>
  inline DEAL_II_ALWAYS_INLINE //
    void
    submit_value(Value const & value, unsigned int const q)
  {
    active->submit_value(value, q);
  }

  template<typename Value>
  inline DEAL_II_ALWAYS_INLINE //
    void
    submit_gradient(Value const & value, unsigned int const q)
  {
    active->submit_gradient(value, q);
  }

  inline DEAL_II_ALWAYS_INLINE //
    auto
    JxW(unsigned int const q) const
  {
    return active->JxW(q);
  }

private:
  dealii::MatrixFree<dim, Number> const * matrix_free;

  bool is_interior_face;

  unsigned int dof_index;
  unsigned int quad_index;
  unsigned int first_component;

  bool is_mixed;

  // integrators indexed by the FE index of the cell and the type of the face
  std::map<std::pair<unsigned int, unsigned int>, std::unique_ptr<Integrator>> integrators;

  Integrator * active = nullptr;
};
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_INTEGRATORS_MIXED_H_ */
