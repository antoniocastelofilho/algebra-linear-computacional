// Poisson on the cube, with m^3 points: conjugate gradients of
// Belos with the algebraic multigrid of MueLu (Trilinos).
#include <cstdlib>
#include <iostream>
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
    GO m = argc > 1 ? std::atoi(argv[1]) : 50, n = m * m * m;

    // rows divided in equal groups among the processes
    auto rows = rcp(new Tpetra::Map<>(n, 0, comm));
    RCP<Mat> A = rcp(new Mat(rows, 7));
    for (LO q = 0; q < (LO)rows->getLocalNumElements(); q++) {
        GO l = rows->getGlobalElement(q);
        GO i = l % m, j = l / m % m, k = l / m / m;
        Teuchos::Array<GO> c;
        Teuchos::Array<double> v;
        auto put = [&](GO col, double val) {
            c.push_back(col); v.push_back(val); };
        put(l, 6);
        if (i > 0) put(l - 1, -1);
        if (i < m - 1) put(l + 1, -1);
        if (j > 0) put(l - m, -1);
        if (j < m - 1) put(l + m, -1);
        if (k > 0) put(l - m * m, -1);
        if (k < m - 1) put(l + m * m, -1);
        A->insertGlobalValues(l, c(), v());
    }
    A->fillComplete();
    RCP<MV> x = rcp(new MV(rows, 1)), b = rcp(new MV(rows, 1));
    b->putScalar(1.0);

    comm->barrier();
    double t = Teuchos::Time::wallTime();
    // start of the excerpt in the book
    Teuchos::ParameterList amg;
    amg.set("verbosity", "none");
    amg.set("problem: symmetric", true);
    RCP<Op> opA = A;
    auto M = MueLu::CreateTpetraPreconditioner<double, LO,
                                       GO, No>(opA, amg);

    using Prob = Belos::LinearProblem<double, MV, Op>;
    RCP<Prob> prob = rcp(new Prob(A, x, b));
    prob->setLeftPrec(M);
    prob->setProblem();

    auto par = Teuchos::parameterList();
    par->set("Convergence Tolerance", 1e-8);
    par->set("Maximum Iterations", 200);
    Belos::SolverFactory<double, MV, Op> factory;
    auto cg = factory.create("CG", par);
    cg->setProblem(prob);
    Belos::ReturnType ok = cg->solve();
    // end of the excerpt in the book
    comm->barrier();
    t = Teuchos::Time::wallTime() - t;

    MV r(rows, 1);              // residual, computed again
    A->apply(*x, r);
    r.update(1.0, *b, -1.0);
    Teuchos::Array<double> nr(1), nb(1);
    r.norm2(nr()); b->norm2(nb());
    if (comm->getRank() == 0)
        std::cout << "Trilinos: m = " << m << ", processes "
                  << comm->getSize() << ", steps "
                  << cg->getNumIters() << ", residual "
                  << nr[0] / nb[0] << ", time " << t << " s"
                  << (ok == Belos::Converged ? "" : " FAILED")
                  << std::endl;
    return 0;
}
