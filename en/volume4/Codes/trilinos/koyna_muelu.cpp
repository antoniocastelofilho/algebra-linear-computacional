// Reads a matrix in blocks of 3 (binary file written by
// write_matrix.py) and solves with Belos and MueLu (Trilinos).
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include <Tpetra_Core.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <BelosTpetraAdapter.hpp>
#include <BelosSolverFactory.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>

using Teuchos::RCP;
using Teuchos::rcp;
using Mat = Tpetra::CrsMatrix<>;
using MV = Tpetra::MultiVector<>;
using Op = Tpetra::Operator<>;
using LO = Mat::local_ordinal_type;
using GO = Mat::global_ordinal_type;
using No = Mat::node_type;

int main(int argc, char **argv)
{
    Tpetra::ScopeGuard scope(&argc, &argv);
    auto comm = Tpetra::getDefaultComm();
    int p = comm->getRank(), np = comm->getSize();
    int kernel = argc > 2 ? std::atoi(argv[2]) : 6;
    double cut = argc > 3 ? std::atof(argv[3]) : 0.0;

    // header: number of rows n and of entries nz
    std::ifstream file(argv[1], std::ios::binary);
    long long n, nz;
    file.read((char *)&n, 8);
    file.read((char *)&nz, 8);
    long long i0 = n / 3 * p / np * 3;
    long long i1 = n / 3 * (p + 1) / np * 3;
    size_t nl = i1 - i0;
    auto load = [&](auto &v, long long start, size_t k) {
        v.resize(k);
        file.seekg(start);
        file.read((char *)v.data(), k * sizeof(v[0])); };
    std::vector<long long> ap;
    std::vector<int> aj;
    std::vector<double> ax, data_;
    long long q = 16;                  // row pointers
    load(ap, q + 8 * i0, nl + 1);
    q += 8 * (n + 1);
    load(aj, q + 4 * ap[0], ap[nl] - ap[0]);
    q += 4 * nz;
    load(ax, q + 8 * ap[0], ap[nl] - ap[0]);
    q += 8 * nz;                       // b and the rigid motions

    auto rows = rcp(new Tpetra::Map<>(n, nl, 0, comm));
    RCP<Mat> A = rcp(new Mat(rows, 81));
    std::vector<GO> col;
    for (size_t i = 0; i < nl; i++) {
        long long a = ap[i] - ap[0], k = ap[i + 1] - ap[i];
        col.assign(&aj[a], &aj[a] + k);
        A->insertGlobalValues(i0 + i, (LO)k, &ax[a], &col[0]);
    }
    A->fillComplete();
    RCP<MV> x = rcp(new MV(rows, 1)), b = rcp(new MV(rows, 1));
    RCP<MV> R = rcp(new MV(rows, kernel));
    for (int j = -1; j < kernel; j++) {
        load(data_, q + 8 * (n * (j + 1) + i0), nl);
        auto v = (j < 0 ? b : R)->getDataNonConst(j < 0 ? 0 : j);
        for (size_t i = 0; i < nl; i++) v[i] = data_[i];
    }

    comm->barrier();
    double t = Teuchos::Time::wallTime();
    // start of the excerpt in the book
    Teuchos::ParameterList amg;
    amg.set("verbosity", "none");
    amg.set("number of equations", 3);
    amg.set("aggregation: drop tol", cut);
    amg.sublist("user data").set("Nullspace", R);
    RCP<Op> opA = A;
    auto M = MueLu::CreateTpetraPreconditioner<double, LO,
                                       GO, No>(opA, amg);
    // end of the excerpt in the book
    comm->barrier();
    double tp = Teuchos::Time::wallTime() - t;
    using Prob = Belos::LinearProblem<double, MV, Op>;
    RCP<Prob> prob = rcp(new Prob(A, x, b));
    prob->setLeftPrec(M);
    prob->setProblem();
    auto par = Teuchos::parameterList();
    par->set("Convergence Tolerance", 1e-8);
    par->set("Maximum Iterations", 2000);
    Belos::SolverFactory<double, MV, Op> factory;
    auto cg = factory.create("CG", par);
    cg->setProblem(prob);
    Belos::ReturnType ok = cg->solve();
    comm->barrier();
    t = Teuchos::Time::wallTime() - t;

    MV r(rows, 1);
    A->apply(*x, r);
    r.update(1.0, *b, -1.0);
    Teuchos::Array<double> nr(1), nb(1);
    r.norm2(nr()); b->norm2(nb());
    if (p == 0)
        std::cout << "MueLu: n = " << n << ", processes " << np
                  << ", steps " << cg->getNumIters()
                  << ", setup " << tp << " s, total " << t
                  << " s, residual " << nr[0] / nb[0]
                  << (ok == Belos::Converged ? "" : " FAILED")
                  << std::endl;
    return 0;
}
