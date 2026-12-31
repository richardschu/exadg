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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_COARSE_GRID_SOLVERS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_COARSE_GRID_SOLVERS_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#ifdef DEAL_II_WITH_PETSC
#  include <deal.II/lac/petsc_solver.h>
#  include <deal.II/lac/petsc_sparse_matrix.h>
#  include <deal.II/lac/petsc_vector.h>
#  include <petscksp.h>
#endif
#ifdef DEAL_II_WITH_TRILINOS
#  include <deal.II/lac/trilinos_solver.h>
#  include <deal.II/lac/trilinos_sparse_matrix.h>
#endif
#include <deal.II/multigrid/mg_base.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/chebyshev_smoother.h>
#include <exadg/solvers_and_preconditioners/portable/coarse_grid_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_amg.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/solvers_and_preconditioners/solvers/sparse_direct_mumps_float.h>
#include <exadg/solvers_and_preconditioners/utilities/linear_algebra_utilities.h>

namespace ExaDG
{
/**
 * Base class for multigrid coarse-grid solvers in order to define update() function in addition to
 * the interface of dealii::MGCoarseGridBase.
 */
template<typename Operator>
class CoarseGridSolverBase
  : public Portable::CoarseGridSolverInterface<typename Operator::value_type>
{
public:
  virtual ~CoarseGridSolverBase(){};

  virtual void
  update() = 0;

  std::pair<unsigned long long, unsigned long long>
  get_coarse_solver_work_stats() const
  {
    return {coarse_solve_calls, coarse_solver_iterations};
  }

protected:
  mutable unsigned long long coarse_solve_calls       = 0;
  mutable unsigned long long coarse_solver_iterations = 0;
};

template<int dim, typename Operator>
class MGCoarseKrylov : public CoarseGridSolverBase<Operator>
{
public:
  typedef typename Operator::value_type Number;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  struct AdditionalData
  {
    /**
     * Constructor.
     */
    AdditionalData()
      : solver_type(MultigridCoarseGridSolver::CG),
        solver_data(SolverData(1e4, 1.e-12, 1.e-3, LinearSolver::Undefined, 100)),
        operator_is_singular(false),
        preconditioner(MultigridCoarseGridPreconditioner::None),
        amg_data(AMGData())
    {
    }

    // Type of Krylov solver
    MultigridCoarseGridSolver solver_type;

    // Solver data
    SolverData solver_data;

    // in case of singular operators (with constant vectors forming the nullspace) the rhs vector
    // has to be projected onto the space of vectors with zero mean prior to solving the coarse
    // grid problem
    bool operator_is_singular;

    // Preconditioner
    MultigridCoarseGridPreconditioner preconditioner;

    // Configuration of AMG settings
    AMGData amg_data;

    // Device used by the AMG preconditioner and by the Krylov solver with this preconditioner
    Device device_amg = Device::CPU;

    // Configuration of vertex-patch settings (for MultigridCoarseGridPreconditioner::VertexPatch)
    VertexPatchData vertex_patch;
  };

  MGCoarseKrylov(Operator const &       pde_operator_in,
                 bool const             initialize,
                 AdditionalData const & additional_data,
                 MPI_Comm const &       comm)
    : pde_operator(pde_operator_in), additional_data(additional_data), mpi_comm(comm)
  {
    if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::PointJacobi)
    {
      preconditioner = std::make_shared<JacobiPreconditioner<Operator>>(pde_operator, initialize);

      std::shared_ptr<JacobiPreconditioner<Operator>> jacobi =
        std::dynamic_pointer_cast<JacobiPreconditioner<Operator>>(preconditioner);
      AssertDimension(jacobi->get_size_of_diagonal(), pde_operator.m());
    }
    else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::BlockJacobi)
    {
      preconditioner =
        std::make_shared<BlockJacobiPreconditioner<Operator>>(pde_operator, initialize);
    }
    else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG)
    {
      preconditioner = std::make_shared<PreconditionerAMG<Operator, Number>>(
        pde_operator, initialize, additional_data.amg_data, additional_data.device_amg);
    }
    else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::VertexPatch)
    {
      preconditioner =
        std::make_shared<VertexPatchPreconditioner<Operator>>(pde_operator,
                                                              initialize,
                                                              additional_data.vertex_patch);
    }
    else
    {
      AssertThrow(
        additional_data.preconditioner == MultigridCoarseGridPreconditioner::None or
          additional_data.preconditioner == MultigridCoarseGridPreconditioner::PointJacobi or
          additional_data.preconditioner == MultigridCoarseGridPreconditioner::BlockJacobi or
          additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG or
          additional_data.preconditioner == MultigridCoarseGridPreconditioner::VertexPatch,
        dealii::ExcMessage("Specified preconditioner coarse grid solver not implemented."));
    }
  }

  void
  update() final
  {
    if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::None)
    {
      // do nothing
    }
    else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::PointJacobi or
            additional_data.preconditioner == MultigridCoarseGridPreconditioner::BlockJacobi or
            additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG or
            additional_data.preconditioner == MultigridCoarseGridPreconditioner::VertexPatch)
    {
      preconditioner->update();
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Not implemented."));
    }
  }

  bool
  is_implemented_on_device() const final
  {
    return additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG and
           additional_data.device_amg == Device::GPU;
  }

  // Same as operator() for vectors on the GPU, see the comments there.
  void
  solve_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src) const final
  {
    AssertThrow(is_implemented_on_device(), dealii::ExcMessage("Not implemented on the device."));

    Portable::VectorDevice<Number> r(src);
    if(additional_data.operator_is_singular)
      r.add(-r.mean_value());

    dst = Number(0.0);

    double const r_norm = r.l2_norm();
    if(r_norm == 0.0)
      return;

    SolverData solver_data = additional_data.solver_data;
    solver_data.abs_tol    = std::min(solver_data.abs_tol, solver_data.rel_tol * r_norm);

    auto const & preconditioner_amg =
      static_cast<PreconditionerAMG<Operator, Number> const &>(*preconditioner);
    this->coarse_solver_iterations +=
      preconditioner_amg.solve_device(dst, r, additional_data.solver_type, solver_data);
    ++this->coarse_solve_calls;
  }

  void
  operator()(unsigned int const, VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not is_implemented_on_device(),
                dealii::ExcMessage("The coarse grid solver is set up for the GPU."));

    VectorType r(src);
    if(additional_data.operator_is_singular)
      dealii::VectorTools::subtract_mean_value(r);

    // The coarse solution must depend on src only and not on the solution of the previous call.
    dst = 0.0;

    // Use a relative tolerance only, since the outer Krylov solver breaks down if the coarse solver
    // returns zero for a small, but non-zero src.
    double const r_norm = r.l2_norm();
    if(r_norm == 0.0)
      return;

    SolverData solver_data = additional_data.solver_data;
    solver_data.abs_tol    = std::min(solver_data.abs_tol, solver_data.rel_tol * r_norm);

    if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG)
    {
      std::shared_ptr<PreconditionerAMG<Operator, Number>> preconditioner_amg =
        std::dynamic_pointer_cast<PreconditionerAMG<Operator, Number>>(preconditioner);

      AssertThrow(preconditioner_amg != nullptr,
                  dealii::ExcMessage("Constructed preconditioner is not of type "
                                     "PreconditionerAMG<Operator, Number>."));

      unsigned int const n_iter = preconditioner_amg->apply_krylov_solver_with_amg_preconditioner(
        dst, r, additional_data.solver_type, solver_data);
      ++this->coarse_solve_calls;
      this->coarse_solver_iterations += n_iter;
    }
    else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::VertexPatch)
    {
      // Matrix-free coarse-grid Krylov solve preconditioned by vertex patches (e.g., Woodbury):
      // stops at rel_tol/abs_tol or cleanly at max_iter without throwing, and uses FGMRES so
      // both linear (Wood0) and iterative (Wood>0) patch solvers are supported with 1 patch apply
      // per iteration.
      double const tol =
        std::max(additional_data.solver_data.abs_tol, additional_data.solver_data.rel_tol * r_norm);
      dealii::IterationNumberControl control(additional_data.solver_data.max_iter,
                                             tol,
                                             false /*log_history*/,
                                             false /*log_result*/);
      typename dealii::SolverFGMRES<VectorType>::AdditionalData fgmres_data(
        additional_data.solver_data.max_krylov_size);
      dealii::SolverFGMRES<VectorType> solver(control, fgmres_data);
      solver.solve(pde_operator, dst, r, *preconditioner);
      ++this->coarse_solve_calls;
      this->coarse_solver_iterations += control.last_step();
    }
    else
    {
      // Overwrite `linear_solver` as enum also enables non-Krylov coarse grid solvers.
      if(additional_data.solver_type == MultigridCoarseGridSolver::CG)
      {
        solver_data.linear_solver = LinearSolver::CG;
      }
      else if(additional_data.solver_type == MultigridCoarseGridSolver::GMRES)
      {
        solver_data.linear_solver = LinearSolver::GMRES;
      }
      else
      {
        AssertThrow(false, dealii::ExcMessage("Not implemented."));
      }

      bool constexpr compute_performance_metrics = false;
      bool constexpr compute_eigenvalues         = false;
      bool use_preconditioner;
      if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::None)
      {
        use_preconditioner = false;
      }
      else if(additional_data.preconditioner == MultigridCoarseGridPreconditioner::PointJacobi or
              additional_data.preconditioner == MultigridCoarseGridPreconditioner::BlockJacobi or
              additional_data.preconditioner == MultigridCoarseGridPreconditioner::AMG)
      {
        use_preconditioner = true;
      }
      else
      {
        AssertThrow(false, dealii::ExcMessage("Not implemented."));
      }

      typedef Krylov::KrylovSolver<Operator, PreconditionerBase<Number>, VectorType> SolverType;

      SolverType solver(pde_operator,
                        preconditioner.get(),
                        solver_data,
                        use_preconditioner,
                        compute_performance_metrics,
                        compute_eigenvalues);

      // Note that the preconditioner has already been updated
      unsigned int const n_iter = solver.solve(dst, r);
      ++this->coarse_solve_calls;
      this->coarse_solver_iterations += n_iter;
    }
  }

private:
  Operator const & pde_operator;

  std::shared_ptr<PreconditionerBase<Number>> preconditioner;

  AdditionalData additional_data;

  MPI_Comm const mpi_comm;
};


template<typename Operator>
class MGCoarseChebyshev : public CoarseGridSolverBase<Operator>
{
public:
  typedef typename Operator::value_type MultigridNumber;

  typedef dealii::LinearAlgebra::distributed::Vector<MultigridNumber> VectorType;

  typedef dealii::PreconditionChebyshev<Operator, VectorType, dealii::DiagonalMatrix<VectorType>>
    DealiiChebyshev;

  MGCoarseChebyshev(Operator const &                          coarse_operator_in,
                    bool const                                initialize_preconditioner_in,
                    double const                              relative_tolerance_in,
                    MultigridCoarseGridPreconditioner const & preconditioner,
                    bool const                                operator_is_singular_in)
    : coarse_operator(coarse_operator_in),
      relative_tolerance(relative_tolerance_in),
      operator_is_singular(operator_is_singular_in)
  {
    AssertThrow(preconditioner == MultigridCoarseGridPreconditioner::PointJacobi,
                dealii::ExcMessage(
                  "Only PointJacobi preconditioner implemented for Chebyshev coarse-grid solver."));

    if(initialize_preconditioner_in)
    {
      update();
    }
  }

  void
  update() final
  {
    // use Chebyshev smoother of high degree to solve the coarse grid problem approximately
    typename DealiiChebyshev::AdditionalData dealii_additional_data;

    std::shared_ptr<dealii::DiagonalMatrix<VectorType>> diagonal_matrix =
      std::make_shared<dealii::DiagonalMatrix<VectorType>>();
    VectorType & diagonal_vector = diagonal_matrix->get_vector();

    coarse_operator.initialize_dof_vector(diagonal_vector);
    coarse_operator.calculate_inverse_diagonal(diagonal_vector);

    std::pair<double, double> eigenvalues =
      estimate_eigenvalues_cg(coarse_operator, diagonal_vector, operator_is_singular);

    double const factor = 1.1;

    dealii_additional_data.preconditioner  = diagonal_matrix;
    dealii_additional_data.max_eigenvalue  = factor * eigenvalues.second;
    dealii_additional_data.smoothing_range = eigenvalues.second / eigenvalues.first * factor;

    double sigma = (1. - std::sqrt(1. / dealii_additional_data.smoothing_range)) /
                   (1. + std::sqrt(1. / dealii_additional_data.smoothing_range));

    // calculate/estimate the number of Chebyshev iterations needed to reach a specified relative
    // solver tolerance
    double const eps = relative_tolerance;

    dealii_additional_data.degree = static_cast<unsigned int>(
      std::log(1. / eps + std::sqrt(1. / eps / eps - 1.)) / std::log(1. / sigma));
    chebyshev_degree                           = dealii_additional_data.degree;
    dealii_additional_data.eig_cg_n_iterations = 0;

    chebyshev_smoother = std::make_shared<DealiiChebyshev>();
    chebyshev_smoother->initialize(coarse_operator, dealii_additional_data);
  }

  void
  operator()(unsigned int const level, VectorType & dst, const VectorType & src) const final
  {
    AssertThrow(chebyshev_smoother.get() != 0,
                dealii::ExcMessage("MGCoarseChebyshev: chebyshev_smoother is not initialized."));

    AssertThrow(level == 0, dealii::ExcNotImplemented());

    chebyshev_smoother->vmult(dst, src);
    ++this->coarse_solve_calls;
    this->coarse_solver_iterations += chebyshev_degree;
  }

private:
  Operator const & coarse_operator;
  double const     relative_tolerance;
  bool const       operator_is_singular;
  unsigned int     chebyshev_degree = 0;

  std::shared_ptr<DealiiChebyshev> chebyshev_smoother;
};

/**
 * The aim of this class is to translate PreconditionerAMG to a coarse-grid solver with the function
 * operator()().
 */
template<int dim, typename Operator>
class MGCoarseAMG : public CoarseGridSolverBase<Operator>
{
private:
  typedef typename Operator::value_type Number;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  MGCoarseAMG(Operator const & op,
              bool const       initialize,
              AMGData          data   = AMGData(),
              Device const     device = Device::CPU)
  {
    amg_preconditioner =
      std::make_shared<PreconditionerAMG<Operator, Number>>(op, initialize, data, device);
  }

  bool
  is_implemented_on_device() const final
  {
    return amg_preconditioner->is_implemented_on_device();
  }

  void
  solve_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src) const final
  {
    amg_preconditioner->vmult_device(dst, src);
    ++this->coarse_solve_calls;
    ++this->coarse_solver_iterations;
  }

  void
  update() final
  {
    amg_preconditioner->update();
  }

  void
  operator()(unsigned int const /*level*/, VectorType & dst, VectorType const & src) const final
  {
    amg_preconditioner->vmult(dst, src);
    ++this->coarse_solve_calls;
    ++this->coarse_solver_iterations;
  }

private:
  std::shared_ptr<PreconditionerAMG<Operator, Number>> amg_preconditioner;
};

/*
 * Sparse direct coarse-grid solver (Trilinos Amesos_Klu, double precision):
 * assembles the coarse operator via init_system_matrix() /
 * calculate_system_matrix() and factorizes it in update().
 */
template<typename Operator>
class MGCoarseDirect : public CoarseGridSolverBase<Operator>
{
private:
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  MGCoarseDirect(Operator const &                      op_in,
                 bool const                            initialize,
                 MultigridCoarseGridDirectSolver const direct_solver_in =
                   MultigridCoarseGridDirectSolver::AmesosKLU)
    : pde_operator(op_in), direct_solver(direct_solver_in)
  {
    MPI_Comm const mpi_comm = pde_operator.get_matrix_free()
                                .get_dof_handler(pde_operator.get_dof_index())
                                .get_mpi_communicator();

    if(direct_solver == MultigridCoarseGridDirectSolver::AmesosKLU)
    {
#ifdef DEAL_II_WITH_TRILINOS
      pde_operator.init_system_matrix(system_matrix, mpi_comm);
#else
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::AmesosKLU requires Trilinos!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPS or
            direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPSBLR)
    {
#ifdef DEAL_II_WITH_PETSC
      petsc_mpi_comm = mpi_comm;
      pde_operator.init_system_matrix(petsc_system_matrix, mpi_comm);
      dealii::IndexSet const & owned = pde_operator.get_matrix_free()
                                         .get_vector_partitioner(pde_operator.get_dof_index())
                                         ->locally_owned_range();
      petsc_src.reinit(owned, mpi_comm);
      petsc_dst.reinit(owned, mpi_comm);
#else
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::PETScMUMPS requires PETSc!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::MUMPSFloat)
    {
      solver_mumps_float = std::make_unique<SparseDirectMUMPSFloat>();
#ifdef DEAL_II_WITH_PETSC
      pde_operator.init_system_matrix(petsc_system_matrix, mpi_comm);
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Unknown coarse-grid direct solver backend."));
    }

    if(initialize)
      this->update();
  }

  MGCoarseDirect(MGCoarseDirect const &) = delete;

  MGCoarseDirect &
  operator=(MGCoarseDirect const &) = delete;

  ~MGCoarseDirect() override
  {
#ifdef DEAL_II_WITH_PETSC
    if(petsc_ksp != nullptr)
      KSPDestroy(&petsc_ksp);
#endif
  }

  void
  update() final
  {
    if(direct_solver == MultigridCoarseGridDirectSolver::AmesosKLU)
    {
#ifdef DEAL_II_WITH_TRILINOS
      system_matrix = 0.0;
      pde_operator.calculate_system_matrix(system_matrix);

#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
      dealii::TrilinosWrappers::SolverDirect::AdditionalData additional_data(false, "Amesos_Klu");
      solver = std::make_unique<dealii::TrilinosWrappers::SolverDirect>(additional_data);
#  else
      dealii::TrilinosWrappers::SolverDirect::AdditionalData additional_data("KLU2");
      solver =
        std::make_unique<dealii::TrilinosWrappers::SolverDirect>(solver_control, additional_data);
      dealii::IndexSet const owned = system_matrix.locally_owned_domain_indices();
      tpetra_src.reinit(owned, system_matrix.get_mpi_communicator());
      tpetra_dst.reinit(owned, system_matrix.get_mpi_communicator());
#  endif
      solver->initialize(system_matrix);
#else
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::AmesosKLU requires Trilinos!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPS or
            direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPSBLR)
    {
#ifdef DEAL_II_WITH_PETSC
      petsc_system_matrix = 0.0;
      pde_operator.calculate_system_matrix(petsc_system_matrix);

      if(petsc_ksp == nullptr)
      {
        PetscErrorCode ierr = KSPCreate(petsc_mpi_comm, &petsc_ksp);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetType(petsc_ksp, KSPPREONLY);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetOperators(petsc_ksp,
                               petsc_system_matrix.petsc_matrix(),
                               petsc_system_matrix.petsc_matrix());
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));

        PC pc;
        ierr = KSPGetPC(petsc_ksp, &pc);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = PCSetType(pc, PCLU);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = PCFactorSetMatSolverType(pc, MATSOLVERMUMPS);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = PCFactorSetUpMatSolverType(pc);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));

        Mat F;
        ierr = PCFactorGetMatrix(pc, &F);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        // METIS nested dissection (ICNTL(7)=5) significantly reduces 3D fill-in
        // and factorization time compared to deal.II's AMF default (ICNTL(7)=2).
        // Increase pivot workspace relaxation ICNTL(14) from 20% to 100% so
        // high-contrast/augmented parallel dynamic pivoting does not hit INFOG(1)=-9.
        ierr = MatMumpsSetIcntl(F, 7, 5);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = MatMumpsSetIcntl(F, 14, 100);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        if(direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPSBLR)
        {
          ierr = MatMumpsSetIcntl(F, 35, 1);
          AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
          ierr = MatMumpsSetCntl(F, 7, 1.0e-4);
          AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        }

        ierr = KSPSetErrorIfNotConverged(petsc_ksp, PETSC_TRUE);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetFromOptions(petsc_ksp);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetUp(petsc_ksp);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetReusePreconditioner(petsc_ksp, PETSC_TRUE);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }
      else
      {
        // Reuse symbolic analysis and METIS ordering; perform numeric refactorization only.
        PetscErrorCode ierr = KSPSetOperators(petsc_ksp,
                                              petsc_system_matrix.petsc_matrix(),
                                              petsc_system_matrix.petsc_matrix());
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetReusePreconditioner(petsc_ksp, PETSC_FALSE);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetUp(petsc_ksp);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = KSPSetReusePreconditioner(petsc_ksp, PETSC_TRUE);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }
#else
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::PETScMUMPS requires PETSc!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::MUMPSFloat)
    {
#ifdef DEAL_II_WITH_PETSC
      petsc_system_matrix = 0.0;
      pde_operator.calculate_system_matrix(petsc_system_matrix);
      solver_mumps_float->factorize(petsc_system_matrix);
#endif
    }
  }

  void
  operator()(unsigned int const /*level*/, VectorType & dst, VectorType const & src) const final
  {
    if(direct_solver == MultigridCoarseGridDirectSolver::AmesosKLU)
    {
#ifdef DEAL_II_WITH_TRILINOS
      AssertThrow(solver != nullptr,
                  dealii::ExcMessage("MGCoarseDirect can not be applied before update()."));

      apply_function_in_double_precision(
        dst,
        src,
        [&](dealii::LinearAlgebra::distributed::Vector<double> &       dst_double,
            dealii::LinearAlgebra::distributed::Vector<double> const & src_double) {
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
          solver->vmult(dst_double, src_double);
#  else
          copy_to_tpetra(tpetra_src, src_double);
          solver->solve(tpetra_dst, tpetra_src);
          copy_from_tpetra(dst_double, tpetra_dst);
#  endif
        });
#else
      (void)dst;
      (void)src;
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::AmesosKLU requires Trilinos!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPS or
            direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPSBLR)
    {
#ifdef DEAL_II_WITH_PETSC
      AssertThrow(petsc_ksp != nullptr,
                  dealii::ExcMessage("MGCoarseDirect can not be applied before update()."));

      unsigned int const n_local = src.locally_owned_size();
      {
        PetscScalar *  array = nullptr;
        PetscErrorCode ierr  = VecGetArray(petsc_src.petsc_vector(), &array);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        for(unsigned int i = 0; i < n_local; ++i)
          array[i] = double(src.local_element(i));
        ierr = VecRestoreArray(petsc_src.petsc_vector(), &array);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }

      {
        PetscErrorCode ierr =
          KSPSolve(petsc_ksp, petsc_src.petsc_vector(), petsc_dst.petsc_vector());
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }

      {
        PetscScalar const * array = nullptr;
        PetscErrorCode      ierr  = VecGetArrayRead(petsc_dst.petsc_vector(), &array);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        for(unsigned int i = 0; i < n_local; ++i)
          dst.local_element(i) = Number(array[i]);
        ierr = VecRestoreArrayRead(petsc_dst.petsc_vector(), &array);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }
#else
      (void)dst;
      (void)src;
      AssertThrow(
        false, dealii::ExcMessage("MultigridCoarseGridDirectSolver::PETScMUMPS requires PETSc!"));
#endif
    }
    else if(direct_solver == MultigridCoarseGridDirectSolver::MUMPSFloat)
    {
      solver_mumps_float->solve(dst, src);
    }
    ++this->coarse_solve_calls;
    ++this->coarse_solver_iterations;
  }

private:
  Operator const &                      pde_operator;
  MultigridCoarseGridDirectSolver const direct_solver;

  std::unique_ptr<SparseDirectMUMPSFloat> solver_mumps_float;

#ifdef DEAL_II_WITH_TRILINOS
  dealii::TrilinosWrappers::SparseMatrix                  system_matrix;
  std::unique_ptr<dealii::TrilinosWrappers::SolverDirect> solver;
#  ifndef DEAL_II_TRILINOS_WITH_EPETRA
  dealii::SolverControl                         solver_control;
  mutable dealii::TrilinosWrappers::MPI::Vector tpetra_src, tpetra_dst;
#  endif
#endif

#ifdef DEAL_II_WITH_PETSC
  MPI_Comm                                   petsc_mpi_comm = MPI_COMM_NULL;
  dealii::PETScWrappers::MPI::SparseMatrix   petsc_system_matrix;
  mutable dealii::PETScWrappers::MPI::Vector petsc_src;
  mutable dealii::PETScWrappers::MPI::Vector petsc_dst;
  KSP                                        petsc_ksp = nullptr;
#endif
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_COARSE_GRID_SOLVERS_H_ */
