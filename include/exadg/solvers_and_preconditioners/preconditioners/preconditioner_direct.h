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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_DIRECT_H_
#define INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_DIRECT_H_

// C/C++
#include <algorithm>
#include <iostream>

// deal.II
#include <deal.II/lac/trilinos_sparse_matrix.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/sparse_cholesky.h>

namespace ExaDG
{
/**
 * Sparse Cholesky factorization of the assembled operator as preconditioner. It is exact for the
 * linearization point of the last update(), so its quality does not depend on the material
 * parameters (e.g. nearly incompressible materials). For symmetric operators; the upper triangle is
 * used. Serial only, intended for small problems.
 */
template<typename Operator, typename Number>
class PreconditionerDirect : public PreconditionerBase<Number>
{
private:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

public:
  PreconditionerDirect(Operator const & pde_operator, bool const initialize)
    : pde_operator(pde_operator)
  {
#ifdef DEAL_II_WITH_TRILINOS
    MPI_Comm const mpi_comm =
      pde_operator.get_matrix_free().get_dof_handler().get_mpi_communicator();
    AssertThrow(dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1,
                dealii::ExcMessage("The direct preconditioner requires a single MPI process."));

    pde_operator.init_system_matrix(system_matrix, mpi_comm);

    // upper triangle by columns = lower triangle by rows of the symmetric matrix
    std::vector<std::int64_t> column_starts(1, 0), row_indices;
    loop_over_lower_triangle([&](int const column, double const) { row_indices.push_back(column); },
                             [&]() { column_starts.push_back(row_indices.size()); });
    cholesky.analyze(column_starts, row_indices);
    values.reserve(row_indices.size());

    if(initialize)
      this->update();
#else
    (void)initialize;
    AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not this->update_needed,
                dealii::ExcMessage("The direct preconditioner has not been updated."));

    solution.resize(src.locally_owned_size());
    for(unsigned int i = 0; i < solution.size(); ++i)
      solution[i] = src.local_element(i);

    cholesky.solve(solution);

    for(unsigned int i = 0; i < solution.size(); ++i)
      dst.local_element(i) = solution[i];
  }

  void
  update() final
  {
#ifdef DEAL_II_WITH_TRILINOS
    // calculate_system_matrix() adds the result
    system_matrix *= 0.0;
    pde_operator.calculate_system_matrix(system_matrix);

    values.clear();
    loop_over_lower_triangle([&](int const, double const value) { values.push_back(value); },
                             [](){});
    double const shift = cholesky.factorize(values);
    if(shift > 0.0)
      std::cout << "Direct preconditioner: the matrix is not positive definite, shifted by "
                << shift << " times its largest diagonal entry." << std::endl;

    this->update_needed = false;
#endif
  }

private:
#ifdef DEAL_II_WITH_TRILINOS
  /**
   * Calls entry(column, value) for the entries with column <= row, columns ascending, and end_row()
   * after each row.
   */
  template<typename Entry, typename EndRow>
  void
  loop_over_lower_triangle(Entry const & entry, EndRow const & end_row) const
  {
    Epetra_CrsMatrix const & matrix = system_matrix.trilinos_matrix();

    std::vector<std::pair<int, double>> row_entries;
    for(int row = 0; row < matrix.NumMyRows(); ++row)
    {
      int      n_entries;
      int *    columns;
      double * row_values;
      matrix.ExtractMyRowView(row, n_entries, row_values, columns);

      row_entries.clear();
      for(int k = 0; k < n_entries; ++k)
      {
        int const column = matrix.LRID(matrix.GCID64(columns[k]));
        if(column <= row)
          row_entries.emplace_back(column, row_values[k]);
      }
      std::sort(row_entries.begin(), row_entries.end());

      for(auto const & [column, value] : row_entries)
        entry(column, value);
      end_row();
    }
  }

  dealii::TrilinosWrappers::SparseMatrix system_matrix;
#endif

  Operator const & pde_operator;

  SparseCholesky              cholesky;
  std::vector<double>         values;
  mutable std::vector<double> solution;
};

} // namespace ExaDG

#endif /* INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_DIRECT_H_ */
