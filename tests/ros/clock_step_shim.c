/* LD_PRELOAD shim: steps the wall clock of one process on a schedule.
 *
 * Stepping the real clock needs root and would affect the whole machine.
 * CLOCK_STEPS_FILE names a file of native 64-bit integers: a count, then that
 * many pairs of (CLOCK_MONOTONIC time, wall offset from then on), both in ns.
 * It starts zeroed and is mapped, so the schedule can be set once every
 * process is ready; the count is written last. CLOCK_MONOTONIC is untouched.
 *
 * A wait with an absolute CLOCK_REALTIME deadline ends when the wall clock
 * reaches the deadline, so a step back during the wait prolongs it by the size
 * of the step. The kernel does that for a real step; here such waits are cut
 * into short slices that check the stepped clock: condition variables, mutexes,
 * reader-writer locks, semaphores, clock_nanosleep() and futexes through
 * syscall(). An absolute wall-clock timerfd cannot be cut up, so arming one
 * aborts the process instead of passing unnoticed. test_clock_shim.py checks
 * each of them.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

#define NS 1000000000LL
#define SLICE_NS 5000000LL

static struct schedule {
  long long count;
  struct { long long at_ns, offset_ns; } steps[16];
} empty, *schedule = &empty;

/* The next definition of a function, looked up once. */
#define REAL(name) ({ \
    static __typeof__(&name) real; \
    if (!real) { \
      real = (__typeof__(&name))dlsym(RTLD_NEXT, #name); \
    } \
    real; })

/* dlsym() alone may return the pre-2.3.2 condition variable on x86-64. */
static __typeof__(&pthread_cond_timedwait) real_cond_timedwait(void)
{
  static __typeof__(&pthread_cond_timedwait) real;
  if (!real) {
    real = (__typeof__(real))dlvsym(RTLD_NEXT, "pthread_cond_timedwait", "GLIBC_2.3.2");
  }
  return real ? real : REAL(pthread_cond_timedwait);
}

static long long raw_ns(clockid_t id)
{
  struct timespec ts;
  REAL(syscall)(SYS_clock_gettime, id, &ts);
  return ts.tv_sec * NS + ts.tv_nsec;
}

static struct timespec to_timespec(long long ns)
{
  struct timespec ts = {ns / NS, ns % NS};
  return ts;
}

__attribute__((constructor)) static void init(void)
{
  /* dlsym() alone may return the pre-2.3.2 condition variable on x86-64. */
  int fd = open(getenv("CLOCK_STEPS_FILE"), O_RDONLY);
  void *map = mmap(NULL, sizeof(empty), PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) {
    abort();
  }
  close(fd);
  schedule = map;
}

static long long offset_ns(void)
{
  long long count = __atomic_load_n(&schedule->count, __ATOMIC_ACQUIRE);
  long long offset = 0, now = count ? raw_ns(CLOCK_MONOTONIC) : 0;
  for (int i = 0; i < count && now >= schedule->steps[i].at_ns; ++i) {
    offset = schedule->steps[i].offset_ns;
  }
  return offset;
}

int clock_gettime(clockid_t id, struct timespec *ts)
{
  int rc = REAL(syscall)(SYS_clock_gettime, id, ts);
  if (rc == 0 && id == CLOCK_REALTIME) {
    *ts = to_timespec(ts->tv_sec * NS + ts->tv_nsec + offset_ns());
  }
  return rc;
}

/* FastDDS computes some deadlines with gettimeofday(). Every way to read the
 * wall clock has to agree: if one lags behind a forward step, deadlines made
 * with it are always in the past and the waiting threads spin. */
int gettimeofday(struct timeval *restrict tv, void *restrict tz)
{
  (void)tz;
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  tv->tv_sec = ts.tv_sec;
  tv->tv_usec = ts.tv_nsec / 1000;
  return 0;
}

time_t time(time_t *out)
{
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  if (out) {
    *out = ts.tv_sec;
  }
  return ts.tv_sec;
}

/* End of the next slice on the real clock, or 0 once the deadline has passed. */
static int next_slice(const struct timespec *deadline, struct timespec *slice)
{
  long long now = raw_ns(CLOCK_REALTIME);
  long long left = deadline->tv_sec * NS + deadline->tv_nsec - (now + offset_ns());
  if (left <= 0) {
    return 0;
  }
  *slice = to_timespec(now + (left < SLICE_NS ? left : SLICE_NS));
  return 1;
}

/* A signal between slices is not lost: the caller's mutex is held there. */
static int sliced_cond_wait(
  pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *deadline)
{
  struct timespec slice;
  while (next_slice(deadline, &slice)) {
    int rc = REAL(pthread_cond_clockwait)(cond, mutex, CLOCK_REALTIME, &slice);
    if (rc != ETIMEDOUT) {
      return rc;
    }
  }
  return ETIMEDOUT;
}

int pthread_cond_timedwait(
  pthread_cond_t *restrict cond, pthread_mutex_t *restrict mutex,
  const struct timespec *restrict deadline)
{
  /* glibc keeps the clock chosen with pthread_condattr_setclock() here. */
  int monotonic = cond->__data.__wrefs & 2;
  return monotonic ? real_cond_timedwait()(cond, mutex, deadline)
                   : sliced_cond_wait(cond, mutex, deadline);
}

int pthread_cond_clockwait(
  pthread_cond_t *restrict cond, pthread_mutex_t *restrict mutex, clockid_t clock,
  const struct timespec *restrict deadline)
{
  return clock == CLOCK_REALTIME ? sliced_cond_wait(cond, mutex, deadline)
                                 : REAL(pthread_cond_clockwait)(cond, mutex, clock, deadline);
}

/* Functions that return the error: repeat ``wait`` on the wall clock until it ends otherwise. */
#define SLICED(deadline, wait) do { \
    struct timespec slice; \
    while (next_slice(deadline, &slice)) { \
      int rc = wait; \
      if (rc != ETIMEDOUT) { \
        return rc; \
      } \
    } \
    return ETIMEDOUT; \
} while (0)

int pthread_mutex_timedlock(pthread_mutex_t *restrict m, const struct timespec *restrict deadline)
{
  if (pthread_mutex_trylock(m) == 0) {
    return 0;  /* also with a deadline in the past */
  }
  SLICED(deadline, REAL(pthread_mutex_timedlock)(m, &slice));
}

int pthread_mutex_clocklock(
  pthread_mutex_t *restrict m, clockid_t clock, const struct timespec *restrict deadline)
{
  return clock == CLOCK_REALTIME ? pthread_mutex_timedlock(m, deadline)
                                 : REAL(pthread_mutex_clocklock)(m, clock, deadline);
}

int pthread_rwlock_timedrdlock(
  pthread_rwlock_t *restrict l, const struct timespec *restrict deadline)
{
  if (pthread_rwlock_tryrdlock(l) == 0) {
    return 0;
  }
  SLICED(deadline, REAL(pthread_rwlock_timedrdlock)(l, &slice));
}

int pthread_rwlock_timedwrlock(
  pthread_rwlock_t *restrict l, const struct timespec *restrict deadline)
{
  if (pthread_rwlock_trywrlock(l) == 0) {
    return 0;
  }
  SLICED(deadline, REAL(pthread_rwlock_timedwrlock)(l, &slice));
}

int pthread_rwlock_clockrdlock(
  pthread_rwlock_t *restrict l, clockid_t clock, const struct timespec *restrict deadline)
{
  return clock == CLOCK_REALTIME ? pthread_rwlock_timedrdlock(l, deadline)
                                 : REAL(pthread_rwlock_clockrdlock)(l, clock, deadline);
}

int pthread_rwlock_clockwrlock(
  pthread_rwlock_t *restrict l, clockid_t clock, const struct timespec *restrict deadline)
{
  return clock == CLOCK_REALTIME ? pthread_rwlock_timedwrlock(l, deadline)
                                 : REAL(pthread_rwlock_clockwrlock)(l, clock, deadline);
}

int sem_timedwait(sem_t *restrict sem, const struct timespec *restrict deadline)
{
  struct timespec slice;
  if (sem_trywait(sem) == 0) {
    return 0;
  }
  while (next_slice(deadline, &slice)) {
    int rc = REAL(sem_timedwait)(sem, &slice);
    if (rc == 0 || errno != ETIMEDOUT) {
      return rc;
    }
  }
  errno = ETIMEDOUT;
  return -1;
}

int sem_clockwait(sem_t *restrict sem, clockid_t clock, const struct timespec *restrict deadline)
{
  return clock == CLOCK_REALTIME ? sem_timedwait(sem, deadline)
                                 : REAL(sem_clockwait)(sem, clock, deadline);
}

int clock_nanosleep(clockid_t clock, int flags, const struct timespec *t, struct timespec *rest)
{
  struct timespec slice;
  if (clock != CLOCK_REALTIME || !(flags & TIMER_ABSTIME)) {
    return REAL(clock_nanosleep)(clock, flags, t, rest);
  }
  while (next_slice(t, &slice)) {
    int rc = REAL(clock_nanosleep)(clock, flags, &slice, NULL);
    if (rc != 0) {
      return rc;
    }
  }
  return 0;
}

int timerfd_settime(int fd, int flags, const struct itimerspec *t, struct itimerspec *old)
{
  char path[64], line[128];
  snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", fd);
  FILE *info = flags & TFD_TIMER_ABSTIME ? fopen(path, "r") : NULL;
  int wall = 0, id;
  while (info && fgets(line, sizeof(line), info)) {
    wall = wall || (sscanf(line, "clockid: %d", &id) == 1 && id == CLOCK_REALTIME);
  }
  if (info) {
    fclose(info);
  }
  /* A time of a few ns only means "now". */
  if (wall && t->it_value.tv_sec > 0) {
    fprintf(stderr, "clock_step_shim: absolute wall-clock timerfd is not emulated\n");
    abort();
  }
  return REAL(timerfd_settime)(fd, flags, t, old);
}

long syscall(long number, ...)
{
  va_list ap;
  long a[6];
  va_start(ap, number);
  for (int i = 0; i < 6; ++i) {
    a[i] = va_arg(ap, long);
  }
  va_end(ap);
  const struct timespec *deadline = (const struct timespec *)a[3];
  int command = a[1] & FUTEX_CMD_MASK;
  int absolute = command == FUTEX_WAIT_BITSET && a[1] & FUTEX_CLOCK_REALTIME;
  if (number != SYS_futex || !absolute || !deadline) {
    return REAL(syscall)(number, a[0], a[1], a[2], a[3], a[4], a[5]);
  }
  struct timespec slice;
  while (next_slice(deadline, &slice)) {
    long rc = REAL(syscall)(number, a[0], a[1], a[2], &slice, a[4], a[5]);
    if (rc == 0 || errno != ETIMEDOUT) {
      return rc;
    }
  }
  errno = ETIMEDOUT;
  return -1;
}
