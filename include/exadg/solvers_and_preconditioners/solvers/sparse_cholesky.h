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

#ifndef INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_CHOLESKY_H_
#define INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_CHOLESKY_H_

// C/C++
#include <cstdint>
#include <memory>
#include <vector>

namespace ExaDG
{
/**
 * Supernodal Cholesky factorization of a sparse symmetric matrix by CHOLMOD, METIS ordering.
 * Requires ExaDG to be configured with EXADG_WITH_CHOLMOD. Most of the run time is spent in BLAS.
 */
class SparseCholesky
{
public:
  SparseCholesky();

  ~SparseCholesky();

  /**
   * Symbolic factorization. The pattern is the upper triangle in compressed column format, with
   * ascending row indices in each column.
   */
  void
  analyze(std::vector<std::int64_t> const & column_starts,
          std::vector<std::int64_t> const & row_indices);

  /**
   * Numeric factorization for the values belonging to the pattern of analyze(). If the matrix A is
   * not positive definite, A + shift * I is factorized, with the smallest shift tried that works.
   * Returns the shift relative to the largest diagonal entry (0 for a positive definite matrix).
   */
  double
  factorize(std::vector<double> const & values);

  /**
   * Overwrites the right-hand side by the solution.
   */
  void
  solve(std::vector<double> & rhs_and_solution) const;

private:
  struct Data;
  std::unique_ptr<Data> data;
};

} // namespace ExaDG

#endif /* INCLUDE_EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_CHOLESKY_H_ */
