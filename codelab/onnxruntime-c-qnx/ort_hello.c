/*
 * ort_hello: run an ONNX model with the onnxruntime C API on QNX 8.0.
 *
 *   ort_hello MODEL.onnx [--no-opt] [--profile PREFIX]
 *
 * The model must have one float32 input and a float32 first output. Dynamic dimensions
 * (-1) are set to 1. Input element i is ((37 * i) % 200 - 100) / 100.0f: the host computes
 * the same float32 operations, so both sides feed identical bit patterns.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <onnxruntime_c_api.h>

static const OrtApi *ort;

/* For brevity this sample exits on the first error; a long-running service would release
 * its objects and keep going. */
static void check(OrtStatus *st)
{
    if (st) {
        fprintf(stderr, "onnxruntime error: %s\n", ort->GetErrorMessage(st));
        ort->ReleaseStatus(st);
        exit(1);
    }
}

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s MODEL.onnx [--no-opt] [--profile PREFIX]\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    if (argc < 2)
        usage(argv[0]);
    int optimize = 1;
    const char *profile = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--no-opt"))
            optimize = 0;
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc)
            profile = argv[++i];
        else
            usage(argv[0]);
    }

    ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!ort) {
        fprintf(stderr, "this onnxruntime is older than the headers used to build %s\n", argv[0]);
        return 1;
    }
    printf("onnxruntime %s\n", OrtGetApiBase()->GetVersionString());

    OrtEnv *env;
    check(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "hello", &env));
    OrtSessionOptions *opts;
    check(ort->CreateSessionOptions(&opts));
    check(ort->SetIntraOpNumThreads(opts, 1)); /* one thread: predictable CPU use beside other work */
    check(ort->SetSessionGraphOptimizationLevel(opts, optimize ? ORT_ENABLE_ALL : ORT_DISABLE_ALL));
    if (profile)
        check(ort->EnableProfiling(opts, profile));
    OrtSession *session;
    check(ort->CreateSession(env, argv[1], opts, &session));

    /* One float32 input; read its name and shape from the model */
    size_t n_in;
    check(ort->SessionGetInputCount(session, &n_in));
    if (n_in != 1) {
        fprintf(stderr, "this sample handles models with exactly one input (this one has %zu)\n", n_in);
        return 1;
    }
    OrtAllocator *alloc;
    check(ort->GetAllocatorWithDefaultOptions(&alloc));
    char *in_name, *out_name;
    check(ort->SessionGetInputName(session, 0, alloc, &in_name));
    check(ort->SessionGetOutputName(session, 0, alloc, &out_name));
    OrtTypeInfo *ti;
    check(ort->SessionGetInputTypeInfo(session, 0, &ti));
    const OrtTensorTypeAndShapeInfo *tsi;
    check(ort->CastTypeInfoToTensorInfo(ti, &tsi));
    if (!tsi) {
        fprintf(stderr, "input 0 is not a tensor\n");
        return 1;
    }
    ONNXTensorElementDataType in_type;
    check(ort->GetTensorElementType(tsi, &in_type));
    size_t ndim;
    check(ort->GetDimensionsCount(tsi, &ndim));
    int64_t dims[8];
    if (in_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || ndim > 8) {
        fprintf(stderr, "this sample needs a float32 input of rank <= 8\n");
        return 1;
    }
    check(ort->GetDimensions(tsi, dims, ndim));
    ort->ReleaseTypeInfo(ti);
    size_t count = 1;
    for (size_t d = 0; d < ndim; d++) {
        if (dims[d] < 0)
            dims[d] = 1; /* dynamic dimension; a fixed 0 stays 0 */
        if (dims[d] > 0 && count > SIZE_MAX / sizeof(float) / (size_t)dims[d]) {
            fprintf(stderr, "input is too large\n");
            return 1;
        }
        count *= (size_t)dims[d];
    }

    float *x = malloc(count ? count * sizeof *x : 1);
    if (!x) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (size_t i = 0; i < count; i++)
        x[i] = (float)((int)((37 * i) % 200) - 100) / 100.0f;

    OrtMemoryInfo *mem;
    check(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    OrtValue *input = NULL, *output = NULL;
    check(ort->CreateTensorWithDataAsOrtValue(mem, x, count * sizeof *x, dims, ndim,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input));
    const char *in_names[] = {in_name}, *out_names[] = {out_name};
    check(ort->Run(session, NULL, in_names, (const OrtValue *const *)&input, 1, out_names, 1, &output));

    OrtTensorTypeAndShapeInfo *oi;
    check(ort->GetTensorTypeAndShape(output, &oi));
    ONNXTensorElementDataType out_type;
    check(ort->GetTensorElementType(oi, &out_type));
    size_t n;
    check(ort->GetTensorShapeElementCount(oi, &n));
    ort->ReleaseTensorTypeAndShapeInfo(oi);
    if (out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fprintf(stderr, "this sample prints float32 outputs only\n");
        return 1;
    }
    float *y;
    check(ort->GetTensorMutableData(output, (void **)&y));
    printf("%s:", out_name); /* 9 significant digits identify a float32 exactly */
    for (size_t i = 0; i < n && i < 8; i++)
        printf(" %.9g", y[i]);
    printf("%s\n", n > 8 ? " ..." : "");

    if (profile) {
        char *file;
        check(ort->SessionEndProfiling(session, alloc, &file));
        printf("profile written to %s\n", file);
        alloc->Free(alloc, file);
    }
    ort->ReleaseValue(output);
    ort->ReleaseValue(input);
    ort->ReleaseMemoryInfo(mem);
    alloc->Free(alloc, in_name);
    alloc->Free(alloc, out_name);
    ort->ReleaseSession(session);
    ort->ReleaseSessionOptions(opts);
    ort->ReleaseEnv(env);
    free(x);
    return 0;
}
