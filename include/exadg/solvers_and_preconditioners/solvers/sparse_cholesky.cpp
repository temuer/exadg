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

// C/C++
#include <algorithm>

// deal.II
#include <deal.II/base/exceptions.h>

// CHOLMOD
#ifdef EXADG_WITH_CHOLMOD
#  include <cholmod.h>
#endif

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/sparse_cholesky.h>

namespace ExaDG
{
#ifdef EXADG_WITH_CHOLMOD

struct SparseCholesky::Data
{
  Data()
  {
    cholmod_l_start(&common);
    common.useGPU             = 0;
    common.supernodal         = CHOLMOD_SUPERNODAL;
    common.nmethods           = 1;
    common.method[0].ordering = CHOLMOD_METIS;
    common.postorder          = 1;
    // a matrix that is not positive definite is handled in factorize()
    common.print = 0;
  }

  ~Data()
  {
    cholmod_l_free_dense(&x, &common);
    cholmod_l_free_dense(&work_1, &common);
    cholmod_l_free_dense(&work_2, &common);
    cholmod_l_free_factor(&factor, &common);
    cholmod_l_free_sparse(&matrix, &common);
    cholmod_l_finish(&common);
  }

  cholmod_common   common;
  cholmod_sparse * matrix = nullptr;
  cholmod_factor * factor = nullptr;
  cholmod_dense *  x      = nullptr;
  cholmod_dense *  work_1 = nullptr;
  cholmod_dense *  work_2 = nullptr;
};

SparseCholesky::SparseCholesky() : data(std::make_unique<Data>())
{
}

SparseCholesky::~SparseCholesky() = default;

void
SparseCholesky::analyze(std::vector<std::int64_t> const & column_starts,
                        std::vector<std::int64_t> const & row_indices)
{
  cholmod_common & c = data->common;
  cholmod_l_free_factor(&data->factor, &c);
  cholmod_l_free_sparse(&data->matrix, &c);

  size_t const n = column_starts.size() - 1;
  // sorted, packed, upper triangle stored
  data->matrix =
    cholmod_l_allocate_sparse(n, n, row_indices.size(), true, true, 1, CHOLMOD_REAL, &c);
  AssertThrow(data->matrix != nullptr, dealii::ExcMessage("CHOLMOD: allocation failed."));
  std::copy(column_starts.begin(),
            column_starts.end(),
            static_cast<std::int64_t *>(data->matrix->p));
  std::copy(row_indices.begin(), row_indices.end(), static_cast<std::int64_t *>(data->matrix->i));

  data->factor = cholmod_l_analyze(data->matrix, &c);
  AssertThrow(data->factor != nullptr and c.status == CHOLMOD_OK,
              dealii::ExcMessage("CHOLMOD: symbolic factorization failed."));
}

double
SparseCholesky::factorize(std::vector<double> const & values)
{
  AssertThrow(data->matrix != nullptr and values.size() == data->matrix->nzmax,
              dealii::ExcMessage("SparseCholesky: call analyze() with this pattern first."));

  std::copy(values.begin(), values.end(), static_cast<double *>(data->matrix->x));

  // the diagonal is the last entry of each column of the upper triangle
  double       max_diagonal  = 0.0;
  auto const * column_starts = static_cast<std::int64_t const *>(data->matrix->p);
  for(size_t j = 0; j < data->matrix->ncol; ++j)
    max_diagonal = std::max(max_diagonal, values[column_starts[j + 1] - 1]);

  for(double const shift : {0.0, 1.e-6, 1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.0})
  {
    double beta[2] = {shift * max_diagonal, 0.0};
    cholmod_l_factorize_p(data->matrix, beta, nullptr, 0, data->factor, &data->common);
    if(data->common.status == CHOLMOD_OK and data->factor->minor == data->factor->n)
      return shift;
    AssertThrow(data->common.status >= CHOLMOD_OK,
                dealii::ExcMessage("CHOLMOD: numeric factorization failed, status " +
                                   std::to_string(data->common.status)));
  }

  AssertThrow(false, dealii::ExcMessage("CHOLMOD: the matrix is far from positive definite."));
  return -1.0;
}

void
SparseCholesky::solve(std::vector<double> & rhs_and_solution) const
{
  cholmod_dense b;
  b.nrow  = rhs_and_solution.size();
  b.ncol  = 1;
  b.nzmax = b.nrow;
  b.d     = b.nrow;
  b.x     = rhs_and_solution.data();
  b.z     = nullptr;
  b.xtype = CHOLMOD_REAL;
  b.dtype = CHOLMOD_DOUBLE;

  // the solution and work vectors are allocated once and reused
  int const ok = cholmod_l_solve2(CHOLMOD_A,
                                  data->factor,
                                  &b,
                                  nullptr,
                                  &data->x,
                                  nullptr,
                                  &data->work_1,
                                  &data->work_2,
                                  &data->common);
  AssertThrow(ok, dealii::ExcMessage("CHOLMOD: solve failed."));

  auto const * x = static_cast<double const *>(data->x->x);
  std::copy(x, x + rhs_and_solution.size(), rhs_and_solution.begin());
}

#else

struct SparseCholesky::Data
{
};

SparseCholesky::SparseCholesky()
{
  AssertThrow(false, dealii::ExcMessage("Configure ExaDG with EXADG_WITH_CHOLMOD=ON."));
}

SparseCholesky::~SparseCholesky() = default;

void
SparseCholesky::analyze(std::vector<std::int64_t> const &, std::vector<std::int64_t> const &)
{
}

double
SparseCholesky::factorize(std::vector<double> const &)
{
  return 0.0;
}

void
SparseCholesky::solve(std::vector<double> &) const
{
}

#endif

} // namespace ExaDG
