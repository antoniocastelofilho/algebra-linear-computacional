// Le uma matriz em blocos de 3 (arquivo binario escrito por
// grava_matriz.py) e resolve com Belos e MueLu (Trilinos).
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
    Tpetra::ScopeGuard inicio(&argc, &argv);
    auto com = Tpetra::getDefaultComm();
    int p = com->getRank(), np = com->getSize();
    int nucleo = argc > 2 ? std::atoi(argv[2]) : 6;
    double corte = argc > 3 ? std::atof(argv[3]) : 0.0;

    // cabecalho: numero de linhas n e de entradas nz
    std::ifstream arq(argv[1], std::ios::binary);
    long long n, nz;
    arq.read((char *)&n, 8);
    arq.read((char *)&nz, 8);
    long long i0 = n / 3 * p / np * 3;
    long long i1 = n / 3 * (p + 1) / np * 3;
    size_t nl = i1 - i0;
    auto le = [&](auto &v, long long inicio, size_t k) {
        v.resize(k);
        arq.seekg(inicio);
        arq.read((char *)v.data(), k * sizeof(v[0])); };
    std::vector<long long> ap;
    std::vector<int> aj;
    std::vector<double> ax, dados;
    long long q = 16;                  // ponteiros das linhas
    le(ap, q + 8 * i0, nl + 1);
    q += 8 * (n + 1);
    le(aj, q + 4 * ap[0], ap[nl] - ap[0]);
    q += 4 * nz;
    le(ax, q + 8 * ap[0], ap[nl] - ap[0]);
    q += 8 * nz;                       // b e os movimentos

    auto linhas = rcp(new Tpetra::Map<>(n, nl, 0, com));
    RCP<Mat> A = rcp(new Mat(linhas, 81));
    std::vector<GO> col;
    for (size_t i = 0; i < nl; i++) {
        long long a = ap[i] - ap[0], k = ap[i + 1] - ap[i];
        col.assign(&aj[a], &aj[a] + k);
        A->insertGlobalValues(i0 + i, (LO)k, &ax[a], &col[0]);
    }
    A->fillComplete();
    RCP<MV> x = rcp(new MV(linhas, 1)), b = rcp(new MV(linhas, 1));
    RCP<MV> R = rcp(new MV(linhas, nucleo));
    for (int j = -1; j < nucleo; j++) {
        le(dados, q + 8 * (n * (j + 1) + i0), nl);
        auto v = (j < 0 ? b : R)->getDataNonConst(j < 0 ? 0 : j);
        for (size_t i = 0; i < nl; i++) v[i] = dados[i];
    }

    com->barrier();
    double t = Teuchos::Time::wallTime();
    // inicio do trecho do livro
    Teuchos::ParameterList amg;
    amg.set("verbosity", "none");
    amg.set("number of equations", 3);
    amg.set("aggregation: drop tol", corte);
    amg.sublist("user data").set("Nullspace", R);
    RCP<Op> opA = A;
    auto M = MueLu::CreateTpetraPreconditioner<double, LO,
                                       GO, No>(opA, amg);
    // fim do trecho do livro
    com->barrier();
    double tp = Teuchos::Time::wallTime() - t;
    using Prob = Belos::LinearProblem<double, MV, Op>;
    RCP<Prob> prob = rcp(new Prob(A, x, b));
    prob->setLeftPrec(M);
    prob->setProblem();
    auto par = Teuchos::parameterList();
    par->set("Convergence Tolerance", 1e-8);
    par->set("Maximum Iterations", 2000);
    Belos::SolverFactory<double, MV, Op> fabrica;
    auto cg = fabrica.create("CG", par);
    cg->setProblem(prob);
    Belos::ReturnType ok = cg->solve();
    com->barrier();
    t = Teuchos::Time::wallTime() - t;

    MV r(linhas, 1);
    A->apply(*x, r);
    r.update(1.0, *b, -1.0);
    Teuchos::Array<double> nr(1), nb(1);
    r.norm2(nr()); b->norm2(nb());
    if (p == 0)
        std::cout << "MueLu: n = " << n << ", processos " << np
                  << ", passos " << cg->getNumIters()
                  << ", preparo " << tp << " s, total " << t
                  << " s, residuo " << nr[0] / nb[0]
                  << (ok == Belos::Converged ? "" : " FALHOU")
                  << std::endl;
    return 0;
}
