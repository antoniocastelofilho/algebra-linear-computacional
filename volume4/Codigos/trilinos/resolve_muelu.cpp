// Poisson no cubo, com m^3 pontos: gradientes conjugados da
// Belos com o multigrid algebrico da MueLu (Trilinos).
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
    Tpetra::ScopeGuard inicio(&argc, &argv);
    auto com = Tpetra::getDefaultComm();
    GO m = argc > 1 ? std::atoi(argv[1]) : 50, n = m * m * m;

    // linhas repartidas em grupos iguais entre os processos
    auto linhas = rcp(new Tpetra::Map<>(n, 0, com));
    RCP<Mat> A = rcp(new Mat(linhas, 7));
    for (LO q = 0; q < (LO)linhas->getLocalNumElements(); q++) {
        GO l = linhas->getGlobalElement(q);
        GO i = l % m, j = l / m % m, k = l / m / m;
        Teuchos::Array<GO> c;
        Teuchos::Array<double> v;
        auto poe = [&](GO col, double val) {
            c.push_back(col); v.push_back(val); };
        poe(l, 6);
        if (i > 0) poe(l - 1, -1);
        if (i < m - 1) poe(l + 1, -1);
        if (j > 0) poe(l - m, -1);
        if (j < m - 1) poe(l + m, -1);
        if (k > 0) poe(l - m * m, -1);
        if (k < m - 1) poe(l + m * m, -1);
        A->insertGlobalValues(l, c(), v());
    }
    A->fillComplete();
    RCP<MV> x = rcp(new MV(linhas, 1)), b = rcp(new MV(linhas, 1));
    b->putScalar(1.0);

    com->barrier();
    double t = Teuchos::Time::wallTime();
    // inicio do trecho do livro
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
    Belos::SolverFactory<double, MV, Op> fabrica;
    auto cg = fabrica.create("CG", par);
    cg->setProblem(prob);
    Belos::ReturnType ok = cg->solve();
    // fim do trecho do livro
    com->barrier();
    t = Teuchos::Time::wallTime() - t;

    MV r(linhas, 1);              // residuo, calculado de novo
    A->apply(*x, r);
    r.update(1.0, *b, -1.0);
    Teuchos::Array<double> nr(1), nb(1);
    r.norm2(nr()); b->norm2(nb());
    if (com->getRank() == 0)
        std::cout << "Trilinos: m = " << m << ", processos "
                  << com->getSize() << ", passos "
                  << cg->getNumIters() << ", residuo "
                  << nr[0] / nb[0] << ", tempo " << t << " s"
                  << (ok == Belos::Converged ? "" : " FALHOU")
                  << std::endl;
    return 0;
}
