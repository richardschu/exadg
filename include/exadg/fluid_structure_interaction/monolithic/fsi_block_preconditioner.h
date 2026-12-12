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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_BLOCK_PRECONDITIONER_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_BLOCK_PRECONDITIONER_H_

// C/C++
#include <functional>

// deal.II
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/monolithic/fsi_schur_preconditioner.h>

namespace ExaDG
{
namespace FSI
{
/*
 * General 2x2 FSI block preconditioner for composed fluid-structure systems
 *
 *   [ A_00   A_01 ] [ z_0 ]   [ r_0 ]
 *   [ A_10   A_11 ] [ z_1 ] = [ r_1 ] ,
 *
 * supporting BlockJacobi, BlockGaussSeidelFluidFirst,
 * BlockGaussSeidelStructureFirst, BlockLowerTriangularSchur, and BlockLDUSchur
 * coupled with any FSISchurPreconditionerBase implementation.
 */
template<typename Number>
class FSIBlockPreconditioner
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  typedef std::function<void(VectorType &, VectorType const &)>   BlockAction;

  FSIBlockPreconditioner(BlockPreconditionerType const              type_in,
                         BlockAction const &                        apply_P00_in,
                         BlockAction const &                        apply_A01_in,
                         BlockAction const &                        apply_A10_in,
                         FSISchurPreconditionerBase<Number> const & schur_preconditioner_in)
    : type(type_in),
      apply_P00(apply_P00_in),
      apply_A01(apply_A01_in),
      apply_A10(apply_A10_in),
      schur_preconditioner(schur_preconditioner_in)
  {
  }

  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const
  {
    VectorType const & r0 = src.block(0);
    VectorType const & r1 = src.block(1);
    VectorType &       z0 = dst.block(0);
    VectorType &       z1 = dst.block(1);

    if(type == BlockPreconditionerType::BlockJacobi)
    {
      apply_P00(z0, r0);
      schur_preconditioner.vmult(z1, r1);
    }
    else if(type == BlockPreconditionerType::BlockGaussSeidelFluidFirst)
    {
      apply_P00(z0, r0);
      VectorType t1(r1);
      apply_A10(t1, z0);
      t1.sadd(-1.0, 1.0, r1);
      schur_preconditioner.apply_unperturbed_structure(z1, t1);
    }
    else if(type == BlockPreconditionerType::BlockGaussSeidelStructureFirst)
    {
      schur_preconditioner.vmult(z1, r1);
      VectorType t0(r0);
      apply_A01(t0, z1);
      t0.sadd(-1.0, 1.0, r0);
      apply_P00(z0, t0);
    }
    else if(type == BlockPreconditionerType::BlockLowerTriangularSchur)
    {
      apply_P00(z0, r0);
      VectorType t1(r1);
      apply_A10(t1, z0);
      t1.sadd(-1.0, 1.0, r1);
      schur_preconditioner.vmult(z1, t1);
    }
    else if(type == BlockPreconditionerType::BlockLDUSchur)
    {
      VectorType y0(r0);
      apply_P00(y0, r0);

      VectorType t1(r1);
      apply_A10(t1, y0);
      t1.sadd(-1.0, 1.0, r1);

      schur_preconditioner.vmult(z1, t1);

      VectorType t0(r0), w0(r0);
      apply_A01(t0, z1);
      apply_P00(w0, t0);

      z0.copy_locally_owned_data_from(y0);
      z0 -= w0;
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Unsupported BlockPreconditionerType."));
    }
  }

private:
  BlockPreconditionerType const              type;
  BlockAction                                apply_P00;
  BlockAction                                apply_A01;
  BlockAction                                apply_A10;
  FSISchurPreconditionerBase<Number> const & schur_preconditioner;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_BLOCK_PRECONDITIONER_H_ */
