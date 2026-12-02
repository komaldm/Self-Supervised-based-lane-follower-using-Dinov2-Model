"""Measured presentation metrics with explicit missing-data and lap provenance."""
import math
import statistics


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentile(values, fraction):
    values = sorted(x for x in values if number(x))
    if not values:
        return None
    position = (len(values)-1)*fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low]+(values[high]-values[low])*(position-low)


def weighted_mean(rows, field):
    values = [(x['monotonic'], x['data'].get(field)) for x in rows
              if number(x.get('monotonic')) and number(x['data'].get(field))]
    values.sort()
    if len(values)<2:
        return values[0][1] if values else None
    duration = values[-1][0]-values[0][0]
    return (sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(values, values[1:]))/duration
            if duration>0 else values[-1][1])


def evaluation_window(record):
    samples = sorted((r for r in record.get('samples', []) if number(r.get('monotonic'))),
                     key=lambda r: r['monotonic'])
    marks = record.get('lap_marks', [])
    start = next((x['monotonic'] for x in marks
                  if x.get('event') == 'start' and number(x.get('monotonic'))), None)
    finish = next((x['monotonic'] for x in marks if x.get('event') == 'finish'
                   and number(x.get('monotonic')) and start is not None and x['monotonic'] > start), None)
    if finish is not None:
        samples = [r for r in samples if start <= r['monotonic'] <= finish]
    return samples, start, finish


def unique_frames(rows):
    seen, result = set(), []
    for row in rows:
        stamp = row['data'].get('source_stamp_ns')
        if isinstance(stamp, int) and stamp > 0:
            if stamp in seen:
                continue
            seen.add(stamp)
        result.append(row)
    return result


def timestamp_delay(row):
    """Returns a value and its scope; never calls header age motor latency."""
    data = row['data']
    exact = data.get('image_to_command_seconds')
    if row['topic'] == 'status' and number(exact) and exact >= 0:
        return exact * 1000, 'Image to command publication'
    age = data.get('source_age')
    if (row['topic'] == 'status' and number(age) and 0 <= age <= .8
            and number(data.get('receipt_age')) and 0 <= data['receipt_age'] <= .35
            and not data.get('rejected_observation')):
        return age * 1000, 'Image age at control tick (proxy)'
    stamp, receipt = data.get('source_stamp_ns'), row.get('received_ros_ns')
    if row['topic'] == 'geometry' and number(stamp) and stamp > 0 and number(receipt):
        age_ms = (receipt - stamp) / 1e6
        if age_ms >= 0:
            return age_ms, 'Image age at geometry receipt (proxy)'
    return None, None


def summarize(record, name='Recording'):
    samples, lap_start, lap_finish = evaluation_window(record)
    metadata = record.get('metadata', {})
    lap = lap_finish-lap_start if lap_finish is not None else None
    duration = lap if lap is not None else samples[-1]['monotonic']-samples[0]['monotonic'] if len(samples)>1 else 0.
    groups = {k:[r for r in samples if r.get('topic')==k] for k in
              ('geometry','status','command','odometry','camera','perception')}
    geometries = unique_frames(groups['geometry'])
    valid = [r for r in geometries if r['data'].get('valid') is True]
    errors = [(r['data']['lookahead_error_units']*r['data']['image_width']/1000)
              for r in valid if number(r['data'].get('lookahead_error_units'))
              and number(r['data'].get('image_width')) and r['data']['image_width']>0]
    statuses = groups['status']
    delays = [timestamp_delay(r) for r in statuses]
    exact = [v for v, kind in delays if kind == 'Image to command publication']
    proxies = [v for v, kind in delays if kind == 'Image age at control tick (proxy)']
    geometry_delays = [timestamp_delay(r)[0] for r in geometries if timestamp_delay(r)[0] is not None]
    latencies = exact or proxies or geometry_delays
    latency_kind = ('Image to command publication' if exact else 'Image age at control tick (proxy)' if proxies
                    else 'Image age at geometry receipt (proxy)' if geometry_delays else 'Unavailable')
    inference, processing, seen_inference = [], [], set()
    for r in groups['perception'] or statuses:
        data = r['data'].get('perception', r['data'])
        if not isinstance(data, dict):
            continue
        latest = data.get('latest') or {}
        stamp = latest.get('source_stamp_ns')
        if stamp and stamp in seen_inference:
            continue
        if stamp:
            seen_inference.add(stamp)
        value = data.get('inference_fps_latest') if isinstance(data, dict) else None
        if number(value) and value>0:
            inference.append(value)
        seconds = latest.get('inference_seconds')
        if number(seconds) and seconds > 0:
            processing.append(seconds)
    def rate(rows, valid_only=False):
        stamps = set(r['data'].get('source_stamp_ns') for r in rows
                     if isinstance(r['data'].get('source_stamp_ns'), int) and r['data']['source_stamp_ns']>0)
        return (max(0,len(stamps)-1)/duration) if len(rows)>1 and duration>0 and stamps else None
    commands = groups['command'] or [dict(r,data={'linear':r['data'].get('commanded_speed')}) for r in statuses]
    moving_duration = sum((b['monotonic']-a['monotonic']) for a,b in zip(commands, commands[1:])
                          if number(a['data'].get('linear')) and a['data']['linear']>.001)
    observed_speed_seconds = sum(b['monotonic']-a['monotonic'] for a,b in zip(commands,commands[1:])
                                 if number(a['data'].get('linear')))
    moving_integral = sum((b['monotonic']-a['monotonic'])*(a['data']['linear']+b['data']['linear'])/2
                          for a,b in zip(commands,commands[1:]) if number(a['data'].get('linear'))
                          and number(b['data'].get('linear')) and a['data']['linear']>.001)
    lost_intervals, lost_start = [], None
    for row in geometries:
        if not row['data'].get('valid') and lost_start is None:
            lost_start = row['monotonic']
        elif row['data'].get('valid') and lost_start is not None:
            lost_intervals.append(row['monotonic']-lost_start)
            lost_start = None
    if lost_start is not None:
        lost_intervals.append(max(0., geometries[-1]['monotonic']-lost_start))
    units = [r['data']['lookahead_error_units'] for r in valid if number(r['data'].get('lookahead_error_units'))]
    near = [r['data']['near']['error_px'] for r in valid if isinstance(r['data'].get('near'),dict)
            and number(r['data']['near'].get('error_px'))]
    fractions = [100*abs(r['data']['near']['offset_lane_fraction']) for r in valid
                 if isinstance(r['data'].get('near'),dict) and number(r['data']['near'].get('offset_lane_fraction'))]
    luminance = [r['data']['roi_luminance_0_255'] for r in groups['camera']
                 if number(r['data'].get('roi_luminance_0_255'))]
    def average(values):
        return statistics.mean(values) if values else None
    def error_stats(values):
        return {'mae':average([abs(v) for v in values]),
                'rmse':math.sqrt(average([v*v for v in values])) if values else None,
                'p95_abs':percentile([abs(v) for v in values],.95)}
    es, us = error_stats(errors), error_stats(units)
    measured = [r['data']['linear'] for r in groups['odometry'] if number(r['data'].get('linear'))]
    counts = {key:len(value) for key,value in groups.items()}
    return {'recording':name,'label':metadata.get('label',''),'lighting':metadata.get('lighting','unassigned'),
        'duration_seconds':duration,'lap_seconds':lap,'lap_source':'Manual start/finish markers' if lap is not None else 'No lap markers',
        'camera_fps':rate(groups['camera']),'processed_fps':rate(geometries),'lane_fps':rate(valid),
        'neural_compute_fps_median':statistics.median(inference) if inference else None,
        'neural_compute_fps_mean':len(processing)/sum(processing) if processing else None,
        'model_processing_ms_mean':1000*average(processing) if processing else None,
        'model_processing_ms_p95':1000*percentile(processing,.95) if processing else None,
        'latency_ms_mean':average(latencies),'latency_ms_p50':percentile(latencies,.5),
        'latency_ms_p95':percentile(latencies,.95),'latency_ms_max':max(latencies) if latencies else None,
        'latency_samples':len(latencies),'latency_kind':latency_kind,
        'center_mae_px':es['mae'],'center_rmse_px':es['rmse'],'center_p95_abs_px':es['p95_abs'],
        'center_bias_px':average(errors),'center_std_px':statistics.pstdev(errors) if errors else None,
        'center_mae_units':us['mae'],'center_rmse_units':us['rmse'],
        'center_max_abs_px':max(abs(x) for x in errors) if errors else None,
        'center_error_samples':len(errors),'near_mae_px':error_stats(near)['mae'],
        'near_p95_abs_px':error_stats(near)['p95_abs'],
        'near_lane_offset_mae_percent':average(fractions),'near_lane_offset_samples':len(fractions),
        'valid_lane_percent':100*len(valid)/len(geometries) if geometries else None,
        'both_boundary_percent':100*sum(r['data'].get('state')==2 for r in geometries)/len(geometries) if geometries else None,
        'single_boundary_percent':100*sum(r['data'].get('state') in (1,3) for r in geometries)/len(geometries) if geometries else None,
        'lane_loss_events':len(lost_intervals) if geometries else None,
        'lane_loss_seconds':sum(lost_intervals) if geometries else None,
        'longest_lane_loss_ms':1000*max(lost_intervals) if lost_intervals else 0. if geometries else None,
        'average_commanded_mps':weighted_mean(commands,'linear'),
        'average_measured_mps':weighted_mean(groups['odometry'],'linear'),
        'average_moving_commanded_mps':moving_integral/moving_duration if moving_duration>0 else None,
        'maximum_measured_mps':max(measured) if measured else None,
        'measured_speed_std_mps':statistics.pstdev(measured) if measured else None,
        'average_abs_commanded_angular':weighted_mean([dict(r,data={'angular':abs(r['data']['angular'])})
            for r in commands if number(r['data'].get('angular'))],'angular'),
        'moving_seconds':moving_duration if commands else None,'completion':metadata.get('completion','Not labeled'),
        'stopped_seconds':max(0.,observed_speed_seconds-moving_duration) if commands else None,
        'command_coverage_percent':100*observed_speed_seconds/duration if duration>0 and commands else None,
        'roi_luminance_mean_0_255':average(luminance),
        'image_sizes':sorted({f'{r["data"]["image_width"]}x{r["data"]["image_height"]}' for r in geometries
                              if number(r['data'].get('image_width')) and number(r['data'].get('image_height'))}),
        'border_contacts':metadata.get('border_contacts'),
        'counts':counts,
        'scope':'Image errors are uncalibrated image-space estimates, not physical cross-track error or ground-truth accuracy. '
                'Timestamp ages include clock/timestamp errors and exclude motor response; odometry is wheel-based. '
                'Lap and contact labels are manual. Missing metrics are not zero.'}
