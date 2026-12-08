/*
 * qv_run: the on-target half of qverify. Runs one ONNX model with the onnxruntime C API
 * on QNX 8.0 and writes its outputs, so the host can check them against references.
 *
 *   qv_run --model M.onnx --in DIR --out DIR [--opt all|disable] [--profile PREFIX] [--threads N]
 *
 * DIR/spec.txt has one line per tensor:  <name> <type> <ndim> <d0> ... <dn-1> <file>
 * where <type> is f32, i64, i32, u8 or bool and <file> is raw little-endian data relative
 * to DIR. Outputs are written the same way.
 * With --profile, onnxruntime's JSON profile (one event per executed kernel) is written and
 * its path printed; the host uses it to prove which kernels actually ran.
 * Plain C, so no C++ runtime of ours shares the process with the package's libc++.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <onnxruntime_c_api.h>

#define MAXT 16
#define MAXD 8

struct dtype {
    const char *name;
    ONNXTensorElementDataType ort;
    size_t size;
};

static const struct dtype DTYPES[] = {
    {"f32", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 4},
    {"i64", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 8},
    {"i32", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 4},
    {"u8", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1},
    {"bool", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, 1},
};
#define NDTYPES (sizeof DTYPES / sizeof DTYPES[0])

struct tensor {
    char name[128], file[256];
    const struct dtype *type;
    int ndim;
    int64_t dims[MAXD];
    size_t count;
    void *data;
};

static const OrtApi *api;

static void die(const char *what, const char *detail)
{
    printf("{\"ok\":false,\"error\":\"%s: %s\"}\n", what, detail ? detail : "");
    fprintf(stderr, "QV_ERROR: %s: %s\n", what, detail ? detail : "");
    exit(1);
}

static void check(OrtStatus *st, const char *what)
{
    if (st)
        die(what, api->GetErrorMessage(st));
}

static const struct dtype *dtype_by_name(const char *s)
{
    for (size_t i = 0; i < NDTYPES; i++)
        if (!strcmp(DTYPES[i].name, s))
            return &DTYPES[i];
    return NULL;
}

static const struct dtype *dtype_by_ort(ONNXTensorElementDataType t)
{
    for (size_t i = 0; i < NDTYPES; i++)
        if (DTYPES[i].ort == t)
            return &DTYPES[i];
    return NULL;
}

static int read_spec(const char *dir, struct tensor *t)
{
    char path[512], line[1024];
    snprintf(path, sizeof path, "%s/spec.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        die("cannot open input spec", path);
    int n = 0;
    while (n < MAXT && fgets(line, sizeof line, f)) {
        struct tensor *x = &t[n];
        char type[8];
        int off = 0;
        if (sscanf(line, "%127s %7s %d%n", x->name, type, &x->ndim, &off) != 3)
            continue;
        x->type = dtype_by_name(type);
        if (!x->type || x->ndim < 0 || x->ndim > MAXD)
            die("unsupported tensor in spec", x->name);
        char *p = line + off;
        x->count = 1;
        for (int i = 0; i < x->ndim; i++) {
            int used = 0;
            long long d;
            if (sscanf(p, "%lld%n", &d, &used) != 1 || d < 0)
                die("bad dims in spec", x->name);
            x->dims[i] = d;
            x->count *= (size_t)d;
            p += used;
        }
        if (sscanf(p, "%255s", x->file) != 1)
            die("missing file in spec", x->name);
        char fp[768];
        snprintf(fp, sizeof fp, "%s/%s", dir, x->file);
        FILE *df = fopen(fp, "rb");
        size_t bytes = x->count * x->type->size;
        x->data = malloc(bytes ? bytes : 1);
        if (!df || !x->data || fread(x->data, 1, bytes, df) != bytes)
            die("cannot read tensor data", fp);
        fclose(df);
        n++;
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *in = NULL, *out = NULL, *opt = "all", *profile = NULL;
    int threads = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--model")) model = argv[i + 1];
        else if (!strcmp(argv[i], "--in")) in = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--opt")) opt = argv[i + 1];
        else if (!strcmp(argv[i], "--profile")) profile = argv[i + 1];
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
    }
    if (!model || !in || !out) {
        fprintf(stderr, "usage: %s --model M --in DIR --out DIR [--opt all|disable] [--profile P] [--threads N]\n", argv[0]);
        return 2;
    }

    api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api)
        die("onnxruntime does not provide this API version", NULL);

    struct tensor inputs[MAXT];
    int nin = read_spec(in, inputs);

    OrtEnv *env;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "qv", &env), "CreateEnv");
    OrtSessionOptions *so;
    check(api->CreateSessionOptions(&so), "CreateSessionOptions");
    check(api->SetIntraOpNumThreads(so, threads), "SetIntraOpNumThreads");
    check(api->SetSessionGraphOptimizationLevel(so, strcmp(opt, "disable") ? ORT_ENABLE_ALL : ORT_DISABLE_ALL),
          "SetSessionGraphOptimizationLevel");
    if (profile)
        check(api->EnableProfiling(so, profile), "EnableProfiling");

    OrtSession *sess;
    check(api->CreateSession(env, model, so, &sess), "CreateSession");
    OrtAllocator *alloc;
    check(api->GetAllocatorWithDefaultOptions(&alloc), "GetAllocator");
    OrtMemoryInfo *mi;
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi), "CreateCpuMemoryInfo");

    size_t n_model_in, n_model_out;
    check(api->SessionGetInputCount(sess, &n_model_in), "SessionGetInputCount");
    check(api->SessionGetOutputCount(sess, &n_model_out), "SessionGetOutputCount");
    if ((int)n_model_in != nin || n_model_out > MAXT)
        die(n_model_out > MAXT ? "model has more outputs than the runner supports" : "input count does not match the model", NULL);

    const char *in_names[MAXT];
    OrtValue *in_vals[MAXT];
    for (size_t i = 0; i < n_model_in; i++) {
        char *name;
        check(api->SessionGetInputName(sess, i, alloc, &name), "SessionGetInputName");
        int k = -1;
        for (int j = 0; j < nin; j++)
            if (!strcmp(inputs[j].name, name))
                k = j;
        if (k < 0)
            die("model input missing from spec", name);
        in_names[i] = inputs[k].name;
        check(api->CreateTensorWithDataAsOrtValue(mi, inputs[k].data, inputs[k].count * inputs[k].type->size,
                                                  inputs[k].dims, (size_t)inputs[k].ndim, inputs[k].type->ort,
                                                  &in_vals[i]),
              "CreateTensor");
        alloc->Free(alloc, name);
    }
    char *out_names_buf[MAXT];
    const char *out_names[MAXT];
    for (size_t i = 0; i < n_model_out; i++) {
        check(api->SessionGetOutputName(sess, i, alloc, &out_names_buf[i]), "SessionGetOutputName");
        out_names[i] = out_names_buf[i];
    }

    OrtValue *outs[MAXT] = {0};
    check(api->Run(sess, NULL, in_names, (const OrtValue *const *)in_vals, n_model_in, out_names, n_model_out, outs),
          "Run");

    char path[768];
    snprintf(path, sizeof path, "%s/spec.txt", out);
    FILE *spec = fopen(path, "w");
    if (!spec)
        die("cannot write output spec", path);
    for (size_t i = 0; i < n_model_out; i++) {
        OrtTensorTypeAndShapeInfo *ti;
        check(api->GetTensorTypeAndShape(outs[i], &ti), "GetTensorTypeAndShape");
        ONNXTensorElementDataType ty;
        check(api->GetTensorElementType(ti, &ty), "GetTensorElementType");
        size_t nd, count;
        check(api->GetDimensionsCount(ti, &nd), "GetDimensionsCount");
        if (nd > MAXD)
            die("output rank exceeds the runner's limit", out_names[i]);
        int64_t dims[MAXD];
        check(api->GetDimensions(ti, dims, nd), "GetDimensions");
        check(api->GetTensorShapeElementCount(ti, &count), "GetTensorShapeElementCount");
        api->ReleaseTensorTypeAndShapeInfo(ti);
        const struct dtype *dt = dtype_by_ort(ty);
        if (!dt)
            die("unsupported output element type", out_names[i]);
        void *data;
        check(api->GetTensorMutableData(outs[i], &data), "GetTensorMutableData");
        fprintf(spec, "%s %s %zu", out_names[i], dt->name, nd);
        for (size_t d = 0; d < nd; d++)
            fprintf(spec, " %lld", (long long)dims[d]);
        fprintf(spec, " out%zu.bin\n", i);
        snprintf(path, sizeof path, "%s/out%zu.bin", out, i);
        FILE *df = fopen(path, "wb");
        if (!df || (count && fwrite(data, dt->size, count, df) != count))
            die("cannot write output", path);
        fclose(df);
    }
    fclose(spec);

    char *prof = NULL;
    if (profile)
        check(api->SessionEndProfiling(sess, alloc, &prof), "SessionEndProfiling");
    printf("{\"ok\":true,\"outputs\":%zu,\"opt\":\"%s\",\"profile\":\"%s\",\"ort_version\":\"%s\"}\n", n_model_out,
           opt, prof ? prof : "", OrtGetApiBase()->GetVersionString());
    if (prof)
        alloc->Free(alloc, prof);
    for (size_t i = 0; i < n_model_out; i++) {
        api->ReleaseValue(outs[i]);
        alloc->Free(alloc, out_names_buf[i]);
    }
    for (size_t i = 0; i < n_model_in; i++)
        api->ReleaseValue(in_vals[i]);
    api->ReleaseMemoryInfo(mi);
    api->ReleaseSession(sess);
    api->ReleaseSessionOptions(so);
    api->ReleaseEnv(env);
    return 0;
}
